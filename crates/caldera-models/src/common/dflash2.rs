use crate::ModelError;
use crate::backend::DraftProposal;

pub const DFLASH2_MAX_ANCESTORS: usize = 16;

#[derive(Debug, Clone, PartialEq)]
pub struct TreeAcceptResult {
    pub accepted_node_indices: Vec<usize>,
    pub accepted_tokens: Vec<u32>,
    pub bonus_token: u32,
    pub p_max_values: Vec<f32>,
}

pub fn validate_rooted_tree(
    tokens: &[u32],
    parent_indices: &[i32],
    depths: &[u32],
) -> Result<(), ModelError> {
    let n = tokens.len();
    if n == 0 || parent_indices.len() != n || depths.len() != n {
        return Err(ModelError::InvalidConfig(format!(
            "invalid draft tree lengths: tokens={} parents={} depths={}",
            n,
            parent_indices.len(),
            depths.len()
        )));
    }
    if parent_indices[0] != -1 || depths[0] != 0 {
        return Err(ModelError::InvalidConfig(format!(
            "draft tree root must have parent=-1 and depth=0, got parent={} depth={}",
            parent_indices[0], depths[0]
        )));
    }
    for i in 1..n {
        let p = parent_indices[i];
        if p < 0 || (p as usize) >= i {
            return Err(ModelError::InvalidConfig(format!(
                "draft tree node {i} parent {p} out of topological range 0..{i}"
            )));
        }
        let expected_depth = depths[p as usize].saturating_add(1);
        if depths[i] != expected_depth {
            return Err(ModelError::InvalidConfig(format!(
                "draft tree node {i} depth {} != parent depth + 1 ({expected_depth})",
                depths[i]
            )));
        }
    }
    Ok(())
}

pub fn chain_to_rooted_tree(
    anchor_token: u32,
    proposal: &DraftProposal,
) -> Result<DraftProposal, ModelError> {
    match proposal {
        DraftProposal::Chain { tokens, .. } => {
            let mut tree_tokens = Vec::with_capacity(1 + tokens.len());
            let mut parent_indices = Vec::with_capacity(1 + tokens.len());
            let mut depths = Vec::with_capacity(1 + tokens.len());
            tree_tokens.push(anchor_token);
            parent_indices.push(-1);
            depths.push(0);
            for (k, &tok) in tokens.iter().enumerate() {
                tree_tokens.push(tok);
                parent_indices.push(k as i32);
                depths.push((k + 1) as u32);
            }
            Ok(DraftProposal::Tree {
                tokens: tree_tokens,
                parent_indices,
                depths,
            })
        }
        DraftProposal::Tree {
            tokens,
            parent_indices,
            depths,
        } => {
            if !tokens.is_empty() && depths.first() == Some(&0) {
                validate_rooted_tree(tokens, parent_indices, depths)?;
                return Ok(proposal.clone());
            }
            if tokens.len() != parent_indices.len() || tokens.len() != depths.len() {
                return Err(ModelError::InvalidConfig(
                    "mismatched unrooted draft tree arrays".into(),
                ));
            }
            let mut tree_tokens = Vec::with_capacity(1 + tokens.len());
            let mut new_parents = Vec::with_capacity(1 + tokens.len());
            let mut new_depths = Vec::with_capacity(1 + tokens.len());
            tree_tokens.push(anchor_token);
            new_parents.push(-1);
            new_depths.push(0);
            for i in 0..tokens.len() {
                let p = parent_indices[i];
                let mapped_p = if p == -1 { 0 } else { p + 1 };
                tree_tokens.push(tokens[i]);
                new_parents.push(mapped_p);
                new_depths.push(depths[i]);
            }
            validate_rooted_tree(&tree_tokens, &new_parents, &new_depths)?;
            Ok(DraftProposal::Tree {
                tokens: tree_tokens,
                parent_indices: new_parents,
                depths: new_depths,
            })
        }
    }
}

pub fn tree_primary_chain(proposal: &DraftProposal) -> Result<DraftProposal, ModelError> {
    match proposal {
        DraftProposal::Chain { .. } => Ok(proposal.clone()),
        DraftProposal::Tree {
            tokens,
            parent_indices,
            depths,
        } => {
            if tokens.is_empty() {
                return Ok(DraftProposal::Chain {
                    tokens: Vec::new(),
                    proposal_probs: None,
                });
            }
            let rooted = depths.first() == Some(&0);
            if rooted {
                validate_rooted_tree(tokens, parent_indices, depths)?;
                let mut chain = Vec::new();
                let mut cur = 0usize;
                loop {
                    let next = ((cur + 1)..tokens.len()).find(|&c| parent_indices[c] == cur as i32);
                    if let Some(child) = next {
                        chain.push(tokens[child]);
                        cur = child;
                    } else {
                        break;
                    }
                }
                Ok(DraftProposal::Chain {
                    tokens: chain,
                    proposal_probs: None,
                })
            } else {
                if tokens.len() != parent_indices.len() || tokens.len() != depths.len() {
                    return Err(ModelError::InvalidConfig(
                        "mismatched unrooted draft tree arrays".into(),
                    ));
                }
                let mut chain = Vec::new();
                let Some(first) = (0..tokens.len()).find(|&i| parent_indices[i] == -1) else {
                    return Ok(DraftProposal::Chain {
                        tokens: chain,
                        proposal_probs: None,
                    });
                };
                chain.push(tokens[first]);
                let mut cur = first;
                loop {
                    let next = ((cur + 1)..tokens.len()).find(|&c| parent_indices[c] == cur as i32);
                    if let Some(child) = next {
                        chain.push(tokens[child]);
                        cur = child;
                    } else {
                        break;
                    }
                }
                Ok(DraftProposal::Chain {
                    tokens: chain,
                    proposal_probs: None,
                })
            }
        }
    }
}

pub fn build_tree_attention_mask(parent_indices: &[i32]) -> Result<Vec<u8>, ModelError> {
    let n = parent_indices.len();
    let mut mask = vec![0u8; n * n];
    for row in 0..n {
        let mut cur = row as i32;
        let mut steps = 0usize;
        while cur >= 0 {
            let idx = cur as usize;
            if idx >= n || steps > n {
                return Err(ModelError::InvalidConfig(format!(
                    "invalid or cyclic parent index {cur} at row {row}"
                )));
            }
            mask[row * n + idx] = 1;
            if idx == 0 && parent_indices[0] == -1 {
                break;
            }
            let next = parent_indices[idx];
            if next >= cur {
                return Err(ModelError::InvalidConfig(format!(
                    "non-topological parent {next} >= {cur} at row {row}"
                )));
            }
            cur = next;
            steps += 1;
        }
    }
    Ok(mask)
}

pub fn build_tree_ancestor_bitmask_u64(parent_indices: &[i32]) -> Result<Vec<u64>, ModelError> {
    let n = parent_indices.len();
    if n > 64 {
        return Err(ModelError::InvalidConfig(format!(
            "tree node count {n} exceeds u64 bitmask capacity 64"
        )));
    }
    let byte_mask = build_tree_attention_mask(parent_indices)?;
    let mut out = vec![0u64; n];
    for row in 0..n {
        let mut bits = 0u64;
        for col in 0..n {
            if byte_mask[row * n + col] != 0 {
                bits |= 1u64 << col;
            }
        }
        out[row] = bits;
    }
    Ok(out)
}

pub fn build_tree_ancestor_offsets_u8(
    parent_indices: &[i32],
    depths: &[u32],
) -> Result<Vec<u8>, ModelError> {
    let n = parent_indices.len();
    if depths.len() != n {
        return Err(ModelError::InvalidConfig(
            "parent_indices and depths length mismatch".into(),
        ));
    }
    if n > u8::MAX as usize {
        return Err(ModelError::InvalidConfig(format!(
            "tree node count {n} exceeds u8 ancestor index capacity"
        )));
    }
    let mut table = vec![0u8; n * DFLASH2_MAX_ANCESTORS];
    for row in 0..n {
        let d = depths[row] as usize;
        if d >= DFLASH2_MAX_ANCESTORS {
            return Err(ModelError::InvalidConfig(format!(
                "tree node {row} depth {d} >= {DFLASH2_MAX_ANCESTORS}"
            )));
        }
        let mut cur = row as i32;
        for slot in (0..=d).rev() {
            if cur < 0 || (cur as usize) >= n {
                return Err(ModelError::InvalidConfig(format!(
                    "invalid ancestor chain for node {row} at depth slot {slot}"
                )));
            }
            table[row * DFLASH2_MAX_ANCESTORS + slot] = cur as u8;
            cur = parent_indices[cur as usize];
        }
    }
    Ok(table)
}

pub fn greedy_accept_chain(
    draft_tokens: &[u32],
    target_picks: &[u32],
    target_pmax: &[f32],
) -> Result<TreeAcceptResult, ModelError> {
    let expected = draft_tokens.len() + 1;
    if target_picks.len() < expected || target_pmax.len() < expected {
        return Err(ModelError::InvalidConfig(format!(
            "target_picks ({}) / target_pmax ({}) smaller than draft_len + 1 ({expected})",
            target_picks.len(),
            target_pmax.len()
        )));
    }
    let mut accepted_node_indices = Vec::with_capacity(expected);
    let mut accepted_tokens = Vec::with_capacity(draft_tokens.len());
    let mut p_max_values = Vec::with_capacity(expected);
    accepted_node_indices.push(0);
    let mut k = 0usize;
    while k < draft_tokens.len() {
        if target_picks[k] == draft_tokens[k] {
            accepted_tokens.push(draft_tokens[k]);
            p_max_values.push(target_pmax[k]);
            accepted_node_indices.push(k + 1);
            k += 1;
        } else {
            break;
        }
    }
    let bonus_token = target_picks[k];
    p_max_values.push(target_pmax[k]);
    Ok(TreeAcceptResult {
        accepted_node_indices,
        accepted_tokens,
        bonus_token,
        p_max_values,
    })
}

pub fn greedy_accept_rooted_tree(
    tokens: &[u32],
    parent_indices: &[i32],
    target_picks: &[u32],
    target_pmax: &[f32],
) -> Result<TreeAcceptResult, ModelError> {
    let n = tokens.len();
    if n == 0 || parent_indices.len() != n || target_picks.len() < n || target_pmax.len() < n {
        return Err(ModelError::InvalidConfig(format!(
            "invalid rooted tree verify inputs: n={n} parents={} picks={} pmax={}",
            parent_indices.len(),
            target_picks.len(),
            target_pmax.len()
        )));
    }
    let mut accepted_node_indices = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut p_max_values = Vec::new();
    let mut cur = 0usize;
    loop {
        let pick = target_picks[cur];
        let pmax = target_pmax[cur];
        p_max_values.push(pmax);
        let matching_child =
            ((cur + 1)..n).find(|&c| parent_indices[c] == cur as i32 && tokens[c] == pick);
        if let Some(child) = matching_child {
            accepted_node_indices.push(child);
            accepted_tokens.push(tokens[child]);
            cur = child;
        } else {
            return Ok(TreeAcceptResult {
                accepted_node_indices,
                accepted_tokens,
                bonus_token: pick,
                p_max_values,
            });
        }
    }
}

pub fn find_ngram_suffix_graft(history: &[u32], anchor_token: u32, max_cont: usize) -> Vec<u32> {
    if history.len() < 3 || max_cont == 0 {
        return Vec::new();
    }
    let scan_start = history.len().saturating_sub(4096);
    let win = &history[scan_start..];
    if win.len() < 3 {
        return Vec::new();
    }
    let p1 = win[win.len() - 1];
    let p2 = win[win.len() - 2];

    if win.len() >= 4 {
        let p3 = win[win.len() - 3];
        let mut idx = win.len() - 1;
        while idx >= 3 {
            if win[idx] == anchor_token
                && win[idx - 1] == p1
                && win[idx - 2] == p2
                && win[idx - 3] == p3
                && idx + 1 < win.len()
            {
                let end = (idx + 1 + max_cont).min(win.len());
                return win[idx + 1..end].to_vec();
            }
            idx -= 1;
        }
    }

    let mut idx = win.len() - 1;
    while idx >= 2 {
        if win[idx] == anchor_token
            && win[idx - 1] == p1
            && win[idx - 2] == p2
            && idx + 1 < win.len()
        {
            let end = (idx + 1 + max_cont).min(win.len());
            return win[idx + 1..end].to_vec();
        }
        idx -= 1;
    }

    let short_start = win.len().saturating_sub(1024);
    let sw = &win[short_start..];
    if sw.len() >= 2 {
        let mut sidx = sw.len() - 1;
        while sidx >= 1 {
            if sw[sidx] == anchor_token && sw[sidx - 1] == p1 && sidx + 1 < sw.len() {
                let end = (sidx + 1 + max_cont.min(2)).min(sw.len());
                return sw[sidx + 1..end].to_vec();
            }
            sidx -= 1;
        }
    }
    Vec::new()
}
