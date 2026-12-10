use anyhow::bail;
use better_harness::{HarnessTree, PathKind, SurfaceSpec, parse_skill_doc};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::Path;

use crate::library::{
    AttributionVerdict, DomainLibrary, LibraryEntryMeta, normalize_lstat, write_atomic_no_symlink,
};

pub const GRAPH_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeStatus {
    Active,
    Deprecated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeKind {
    Requires,
    CoSucceeded,
    Supersedes,
}

impl EdgeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Requires => "requires",
            Self::CoSucceeded => "co_succeeded",
            Self::Supersedes => "supersedes",
        }
    }
}

/// Experience node corresponding to one archived harness entry in a domain library.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphNode {
    pub entry_slug: String,
    pub task_slug: String,
    pub digest: String,
    #[serde(default)]
    pub skills: Vec<String>,
    #[serde(default)]
    pub skill_requires: BTreeMap<String, Vec<String>>,
    pub used_count: u64,
    pub helped_count: u64,
    pub hurt_count: u64,
    pub no_effect_count: u64,
    #[serde(default)]
    pub confounded_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_used_at: Option<String>,
    pub created_at: String,
    pub status: NodeStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deprecated_reason: Option<String>,
}

impl GraphNode {
    /// Deterministic signal-to-noise ranking score for Top-K active subgraph retrieval.
    pub fn score(&self) -> f64 {
        let num = (self.helped_count as f64) * 2.0 + 1.0;
        let den = (self.hurt_count as f64) * 2.5 + (self.no_effect_count as f64) * 0.5 + 1.0;
        num / den
    }
}

/// Directed edge between two experience nodes (`from -> to`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphEdge {
    pub from: String,
    pub to: String,
    pub kind: EdgeKind,
    pub weight: f64,
}

/// Compositional experience graph persisted at `<better_home>/library/<domain>/graph.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperienceGraph {
    pub version: u32,
    pub domain: String,
    pub nodes: BTreeMap<String, GraphNode>,
    pub edges: Vec<GraphEdge>,
}

impl ExperienceGraph {
    pub fn new(domain: impl Into<String>) -> Self {
        Self {
            version: GRAPH_SCHEMA_VERSION,
            domain: domain.into(),
            nodes: BTreeMap::new(),
            edges: Vec::new(),
        }
    }

    /// Load `<domain>/graph.json` (rejecting symlinks) and reconcile it against current on-disk
    /// library entries so deleted or externally added entries stay synchronized.
    pub fn load_or_rebuild(lib: &DomainLibrary, spec: &SurfaceSpec) -> anyhow::Result<Self> {
        // Verify ancestor directories (`library/` and `<domain>/`) before touching `graph.json`.
        if !lib.verify_domain_dirs()? {
            return Ok(Self::new(lib.domain()));
        }
        // Propagate symlink / non-directory errors on `harnesses/` instead of treating as empty.
        let on_disk = lib.list_entries_checked()?;

        let path = normalize_lstat(&lib.graph_path());
        let mut graph = match fs::symlink_metadata(&path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_file() {
                    bail!("refusing to read symlink or non-file graph at {}", path.display());
                }
                let raw = fs::read_to_string(&path)?;
                serde_json::from_str::<ExperienceGraph>(&raw)
                    .unwrap_or_else(|_| Self::new(lib.domain()))
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Self::new(lib.domain()),
            Err(err) => return Err(err.into()),
        };

        graph.domain = lib.domain().to_string();
        graph.version = GRAPH_SCHEMA_VERSION;

        let disk_slugs: BTreeSet<String> = on_disk.iter().map(|m| m.entry_slug.clone()).collect();

        // Remove orphaned nodes and edges whose entries no longer exist on disk.
        graph.nodes.retain(|slug, _| disk_slugs.contains(slug));
        graph
            .edges
            .retain(|e| disk_slugs.contains(&e.from) && disk_slugs.contains(&e.to) && e.from != e.to);

        // Ensure every on-disk entry has a node with current skill metadata.
        for meta in &on_disk {
            let (skills, skill_requires) = match lib.load_entry_with_spec(&meta.entry_slug, spec) {
                Ok((_, tree)) => extract_skill_metadata(&tree, spec),
                Err(_) => (Vec::new(), BTreeMap::new()),
            };
            graph
                .nodes
                .entry(meta.entry_slug.clone())
                .and_modify(|n| {
                    n.digest = meta.digest.clone();
                    n.task_slug = meta.task_slug.clone();
                    n.skills = skills.clone();
                    n.skill_requires = skill_requires.clone();
                })
                .or_insert_with(|| GraphNode {
                    entry_slug: meta.entry_slug.clone(),
                    task_slug: meta.task_slug.clone(),
                    digest: meta.digest.clone(),
                    skills,
                    skill_requires,
                    used_count: 0,
                    helped_count: u64::from(meta.attribution == AttributionVerdict::Helped),
                    hurt_count: 0,
                    no_effect_count: 0,
                    confounded_count: 0,
                    last_used_at: None,
                    created_at: meta.created_at.clone(),
                    status: NodeStatus::Active,
                    deprecated_reason: None,
                });
        }

        graph.refresh_requires_edges();
        graph.normalize_edges();
        Ok(graph)
    }

    pub fn save_atomic(&self, path: &Path) -> anyhow::Result<()> {
        let raw = serde_json::to_vec_pretty(self)?;
        write_atomic_no_symlink(path, &raw)
    }

    /// Update graph when a new entry is archived: upsert node, supersede older active entries
    /// for the same `task_slug`, wire `requires` edges, and reinforce `co_succeeded` edges.
    pub fn on_archive(
        &mut self,
        meta: &LibraryEntryMeta,
        tree: &HarnessTree,
        referenced_entries: &[String],
        spec: &SurfaceSpec,
    ) {
        let (skills, skill_requires) = extract_skill_metadata(tree, spec);
        let initial_helped = u64::from(meta.attribution == AttributionVerdict::Helped);

        self.nodes
            .entry(meta.entry_slug.clone())
            .and_modify(|n| {
                n.digest = meta.digest.clone();
                n.task_slug = meta.task_slug.clone();
                n.skills = skills.clone();
                n.skill_requires = skill_requires.clone();
                n.status = NodeStatus::Active;
                n.deprecated_reason = None;
            })
            .or_insert_with(|| GraphNode {
                entry_slug: meta.entry_slug.clone(),
                task_slug: meta.task_slug.clone(),
                digest: meta.digest.clone(),
                skills,
                skill_requires,
                used_count: 0,
                helped_count: initial_helped,
                hurt_count: 0,
                no_effect_count: 0,
                confounded_count: 0,
                last_used_at: None,
                created_at: meta.created_at.clone(),
                status: NodeStatus::Active,
                deprecated_reason: None,
            });

        // Supersede older active entries for the same task_slug.
        let superseded: Vec<String> = self
            .nodes
            .values()
            .filter(|n| {
                n.entry_slug != meta.entry_slug
                    && n.task_slug == meta.task_slug
                    && n.status == NodeStatus::Active
            })
            .map(|n| n.entry_slug.clone())
            .collect();
        for old_slug in superseded {
            if let Some(old_node) = self.nodes.get_mut(&old_slug) {
                old_node.status = NodeStatus::Deprecated;
                old_node.deprecated_reason = Some(format!("superseded by {}", meta.entry_slug));
            }
            self.upsert_edge(&meta.entry_slug, &old_slug, EdgeKind::Supersedes, 1.0);
        }

        // Reinforce co-succeeded edges when referenced entries contributed to a helped/confounded win.
        if matches!(
            meta.attribution,
            AttributionVerdict::Helped | AttributionVerdict::Confounded
        ) {
            let mut seen_refs = BTreeSet::new();
            for ref_slug in referenced_entries {
                if seen_refs.insert(ref_slug.as_str())
                    && ref_slug != &meta.entry_slug
                    && self.nodes.contains_key(ref_slug)
                {
                    self.reinforce_edge(&meta.entry_slug, ref_slug, EdgeKind::CoSucceeded, 1.0);
                }
            }
        }

        self.refresh_requires_edges();
        self.normalize_edges();
    }

    /// Record real execution feedback for library entries referenced during an evolution run
    /// and apply deterministic auto-deprecation when entries repeatedly hurt or have zero effect.
    /// Returns `true` if at least one existing node was updated.
    pub fn record_feedback(
        &mut self,
        referenced_entries: &[String],
        verdict: AttributionVerdict,
    ) -> bool {
        let now = Utc::now().to_rfc3339();
        let mut seen = BTreeSet::new();
        let mut changed = false;
        let mut status_changed = false;
        for slug in referenced_entries {
            if !seen.insert(slug.as_str()) {
                continue;
            }
            let Some(node) = self.nodes.get_mut(slug) else {
                continue;
            };
            changed = true;
            node.used_count += 1;
            node.last_used_at = Some(now.clone());
            match verdict {
                AttributionVerdict::Helped => node.helped_count += 1,
                AttributionVerdict::Hurt => node.hurt_count += 1,
                AttributionVerdict::NoObservedEffect => node.no_effect_count += 1,
                AttributionVerdict::Confounded => node.confounded_count += 1,
            }

            if node.status == NodeStatus::Active {
                if verdict == AttributionVerdict::Hurt
                    && node.hurt_count >= 2
                    && node.hurt_count > node.helped_count
                {
                    node.status = NodeStatus::Deprecated;
                    node.deprecated_reason =
                        Some("auto-deprecated after repeated hurt outcomes".to_string());
                    status_changed = true;
                } else if verdict == AttributionVerdict::NoObservedEffect
                    && node.no_effect_count >= 4
                    && node.helped_count == 0
                {
                    node.status = NodeStatus::Deprecated;
                    node.deprecated_reason =
                        Some("auto-deprecated after repeated zero-effect uses".to_string());
                    status_changed = true;
                }
            }
        }
        if status_changed {
            self.refresh_requires_edges();
            self.normalize_edges();
        }
        changed
    }

    /// Select up to `max_entries` active nodes ranked by signal-to-noise score, pulling in
    /// transitive `Requires` dependencies so retrieved components are self-consistent.
    pub fn select_top_k_subgraph(&self, max_entries: usize) -> Vec<String> {
        if max_entries == 0 {
            return Vec::new();
        }
        let mut active: Vec<&GraphNode> = self
            .nodes
            .values()
            .filter(|n| n.status == NodeStatus::Active)
            .collect();
        active.sort_by(|a, b| compare_nodes(a, b));

        let mut selected: Vec<String> = Vec::new();
        let mut visited: BTreeSet<String> = BTreeSet::new();

        for seed in active {
            if selected.len() >= max_entries {
                break;
            }
            if visited.contains(&seed.entry_slug) {
                continue;
            }

            // BFS transitive `Requires` closure starting at `seed` (bounded to `max_entries`).
            let mut queue = VecDeque::new();
            queue.push_back(seed.entry_slug.clone());
            while let Some(cur) = queue.pop_front() {
                if selected.len() >= max_entries {
                    break;
                }
                if !visited.insert(cur.clone()) {
                    continue;
                }
                if self
                    .nodes
                    .get(&cur)
                    .is_some_and(|n| n.status == NodeStatus::Active)
                {
                    selected.push(cur.clone());
                    for edge in &self.edges {
                        if edge.from == cur
                            && edge.kind == EdgeKind::Requires
                            && !visited.contains(&edge.to)
                        {
                            queue.push_back(edge.to.clone());
                        }
                    }
                }
            }
        }

        selected
    }

    /// Mark low-SNR active nodes as `Deprecated` (non-destructive: files remain auditable on disk).
    /// Returns the list of slugs marked (or that would be marked when `dry_run == true`).
    pub fn prune(&mut self, max_no_effect: u64, dry_run: bool) -> Vec<String> {
        let mut targets = Vec::new();
        for node in self.nodes.values() {
            if node.status != NodeStatus::Active {
                continue;
            }
            let hurt_dominant = node.hurt_count > node.helped_count;
            let stale_no_effect =
                max_no_effect > 0 && node.no_effect_count >= max_no_effect && node.helped_count == 0;
            if hurt_dominant || stale_no_effect {
                targets.push((
                    node.entry_slug.clone(),
                    if hurt_dominant {
                        format!(
                            "pruned: hurt_count ({}) > helped_count ({})",
                            node.hurt_count, node.helped_count
                        )
                    } else {
                        format!(
                            "pruned: no_effect_count ({}) >= {max_no_effect} with 0 helped",
                            node.no_effect_count
                        )
                    },
                ));
            }
        }
        if !dry_run && !targets.is_empty() {
            for (slug, reason) in &targets {
                if let Some(node) = self.nodes.get_mut(slug) {
                    node.status = NodeStatus::Deprecated;
                    node.deprecated_reason = Some(reason.clone());
                }
            }
            self.refresh_requires_edges();
            self.normalize_edges();
        }
        targets.into_iter().map(|(s, _)| s).collect()
    }

    /// Re-activate a previously deprecated entry manually.
    pub fn restore(&mut self, entry_slug: &str) -> bool {
        if let Some(node) = self.nodes.get_mut(entry_slug) {
            node.status = NodeStatus::Active;
            node.deprecated_reason = None;
            self.refresh_requires_edges();
            self.normalize_edges();
            return true;
        }
        false
    }

    pub fn format_human(&self) -> String {
        self.format_human_inner(None)
    }

    /// Render a human-readable summary restricted to `only_slugs` (and edges between them),
    /// ensuring Proposer sandboxes never see unmaterialized library entries in `GRAPH.txt`.
    pub fn format_human_filtered(&self, only_slugs: &BTreeSet<&str>) -> String {
        self.format_human_inner(Some(only_slugs))
    }

    fn format_human_inner(&self, only_slugs: Option<&BTreeSet<&str>>) -> String {
        let mut ranked: Vec<&GraphNode> = self
            .nodes
            .values()
            .filter(|n| only_slugs.is_none_or(|set| set.contains(n.entry_slug.as_str())))
            .collect();
        let filtered_edges: Vec<&GraphEdge> = self
            .edges
            .iter()
            .filter(|e| {
                only_slugs.is_none_or(|set| {
                    set.contains(e.from.as_str()) && set.contains(e.to.as_str())
                })
            })
            .collect();
        let mut out = format!(
            "Experience Graph `{}` ({} node(s), {} edge(s))\n",
            self.domain,
            ranked.len(),
            filtered_edges.len()
        );
        if ranked.is_empty() {
            out.push_str("  (empty)\n");
            return out;
        }
        out.push_str("\nNodes:\n");
        ranked.sort_by(|a, b| {
            let status_ord = |s: NodeStatus| match s {
                NodeStatus::Active => 0u8,
                NodeStatus::Deprecated => 1u8,
            };
            status_ord(a.status)
                .cmp(&status_ord(b.status))
                .then_with(|| b.score().total_cmp(&a.score()))
                .then_with(|| a.entry_slug.cmp(&b.entry_slug))
        });
        for n in ranked {
            let st = match n.status {
                NodeStatus::Active => "active",
                NodeStatus::Deprecated => "deprecated",
            };
            let skills_s = if n.skills.is_empty() {
                "-".to_string()
            } else {
                n.skills.join(",")
            };
            out.push_str(&format!(
                "  - {:<32} [{}] score={:.2} used={} helped={} hurt={} no_eff={} skills=[{}]",
                n.entry_slug,
                st,
                n.score(),
                n.used_count,
                n.helped_count,
                n.hurt_count,
                n.no_effect_count,
                skills_s
            ));
            if let Some(ref reason) = n.deprecated_reason {
                out.push_str(&format!(" ({reason})"));
            }
            out.push('\n');
        }
        if !filtered_edges.is_empty() {
            out.push_str("\nEdges:\n");
            for e in filtered_edges {
                out.push_str(&format!(
                    "  - {} --{}({:.1})--> {}\n",
                    e.from,
                    e.kind.as_str(),
                    e.weight,
                    e.to
                ));
            }
        }
        out
    }

    fn upsert_edge(&mut self, from: &str, to: &str, kind: EdgeKind, weight: f64) {
        if from == to {
            return;
        }
        if let Some(existing) = self
            .edges
            .iter_mut()
            .find(|e| e.from == from && e.to == to && e.kind == kind)
        {
            existing.weight = weight;
        } else {
            self.edges.push(GraphEdge {
                from: from.to_string(),
                to: to.to_string(),
                kind,
                weight,
            });
        }
    }

    fn reinforce_edge(&mut self, from: &str, to: &str, kind: EdgeKind, delta: f64) {
        if from == to {
            return;
        }
        if let Some(existing) = self
            .edges
            .iter_mut()
            .find(|e| e.from == from && e.to == to && e.kind == kind)
        {
            existing.weight += delta;
        } else {
            self.edges.push(GraphEdge {
                from: from.to_string(),
                to: to.to_string(),
                kind,
                weight: delta,
            });
        }
    }

    /// Rebuild `Requires` edges whenever skill providers or requirements change.
    /// Links each active requiring node to only the single highest-ranked active provider
    /// for each required skill (avoiding O(N^2) cliques and stale edges from/to deprecated nodes).
    fn refresh_requires_edges(&mut self) {
        self.edges.retain(|e| e.kind != EdgeKind::Requires);

        // Map each skill name -> active provider nodes sorted best-first.
        let mut providers: BTreeMap<String, Vec<&GraphNode>> = BTreeMap::new();
        for node in self.nodes.values() {
            if node.status != NodeStatus::Active {
                continue;
            }
            for skill in &node.skills {
                providers.entry(skill.clone()).or_default().push(node);
            }
        }
        for list in providers.values_mut() {
            list.sort_by(|a, b| compare_nodes(a, b));
        }

        let mut new_edges = Vec::new();
        for node in self.nodes.values() {
            if node.status != NodeStatus::Active {
                continue;
            }
            for reqs in node.skill_requires.values() {
                for req in reqs {
                    if let Some(candidates) = providers.get(req)
                        && let Some(best) =
                            candidates.iter().find(|c| c.entry_slug != node.entry_slug)
                    {
                        new_edges.push((node.entry_slug.clone(), best.entry_slug.clone()));
                    }
                }
            }
        }
        for (from, to) in new_edges {
            self.upsert_edge(&from, &to, EdgeKind::Requires, 1.0);
        }
    }

    fn normalize_edges(&mut self) {
        self.edges.sort_by(|a, b| {
            a.from
                .cmp(&b.from)
                .then_with(|| a.kind.cmp(&b.kind))
                .then_with(|| a.to.cmp(&b.to))
        });
        self.edges
            .dedup_by(|a, b| a.from == b.from && a.to == b.to && a.kind == b.kind);
    }
}

fn compare_nodes(a: &GraphNode, b: &GraphNode) -> std::cmp::Ordering {
    b.score()
        .total_cmp(&a.score())
        .then_with(|| b.helped_count.cmp(&a.helped_count))
        .then_with(|| b.created_at.cmp(&a.created_at))
        .then_with(|| a.entry_slug.cmp(&b.entry_slug))
}

fn extract_skill_metadata(
    tree: &HarnessTree,
    spec: &SurfaceSpec,
) -> (Vec<String>, BTreeMap<String, Vec<String>>) {
    let mut skills = Vec::new();
    let mut skill_requires = BTreeMap::new();
    for (rel, content) in &tree.files {
        if let Ok((_, PathKind::SkillDoc { name })) = spec.classify(rel) {
            skills.push(name.clone());
            if let Ok((meta, _)) = parse_skill_doc(content)
                && !meta.requires.is_empty()
            {
                let mut clean = BTreeSet::new();
                for raw_req in meta.requires {
                    let req = raw_req.trim();
                    if req.is_empty() {
                        continue;
                    }
                    if req.contains('/') {
                        if let Ok((_, PathKind::SkillDoc { name: target })) = spec.classify(req) {
                            clean.insert(target);
                        }
                    } else if let Ok((_, PathKind::SkillDoc { name: target })) =
                        spec.classify(&format!("skills/{req}/SKILL.md"))
                    {
                        clean.insert(target);
                    }
                }
                if !clean.is_empty() {
                    skill_requires.insert(name, clean.into_iter().collect());
                }
            }
        }
    }
    skills.sort();
    skills.dedup();
    (skills, skill_requires)
}
