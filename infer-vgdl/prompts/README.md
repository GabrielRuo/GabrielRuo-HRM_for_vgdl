# System Prompt Variants

This document tracks all system prompt variants for testing LLM agent performance on VGDL games.

## Challenges Being Addressed

Based on observations from `bait_vgfmri4` level 3:

1. **Path finding**: Models struggle to recognize that walls have gaps (e.g., only one hole in a wall separating two areas)
2. **Interaction discovery**: Models have difficulty discovering that pushing BROWN box into BLUE hole fills/removes both
3. **Planning**: Even when interactions are known, models struggle to plan the sequence: push box -> fill hole -> cross -> reach goal

## Variant Overview

| Variant | File | Reasoning Style | Strategy Focus | Notes Format |
|---------|------|-----------------|----------------|--------------|
| Baseline | `baseline.txt` | JSON | original | freeform |
| A | `variant_a_spatial.txt` | JSON | wall/gap analysis | freeform |
| B | `variant_b_interaction.txt` | JSON | object-object | freeform |
| C | `variant_c_backward.txt` | JSON | backward planning | freeform |
| D | `variant_d_combined.txt` | JSON | A+B+C combined | freeform |
| E | `variant_e_explicit_hint.txt` | JSON | explicit hole hint | freeform |
| F | `variant_f_minimal.txt` | JSON | stripped (ablation) | freeform |
| G | `variant_g_freeform.txt` | freeform | original | freeform |
| H | `variant_h_freeform_combined.txt` | freeform | A+B+C combined | freeform |
| I | `variant_i_freeform_hint.txt` | freeform | explicit hole hint | freeform |
| J | `variant_j_structured_notes.txt` | JSON | original | RULES/TODO/FAILED |
| K | `variant_k_todo_notes.txt` | JSON | original | DONE/NEXT/BLOCKED |
| L | `variant_l_action_queue.txt` | JSON | original | KNOW/PLAN/STEP |

## Variant Details

### Strategy Variants (A-F)

**A - Spatial Analysis**
- Added: "Analyze map structure from wall positions", "Find gaps/openings in walls", "Gaps may be the ONLY way to reach certain areas"
- Tests: Does explicit spatial reasoning help path finding?

**B - Object-Object Interaction**
- Added: "Objects interact with OTHER objects", "Push X into Y triggers effects", "Another object could remove blockers"
- Tests: Does prompting for object-object interactions help discovery?

**C - Backward Planning**
- Added: "Plan BACKWARDS from goal", "What blocks the goal?", "How could blocker be removed?"
- Tests: Does backward chaining help connect goals to actions?

**D - Combined**
- Merges A + B + C into structured subsections (Map Analysis, Object Interactions, Backward Planning)
- Tests: Is combining all three better than individual prompts?

**E - Explicit Hint**
- Added: "Holes kill avatar but can be filled by pushing objects into them", "Filled hole becomes passable"
- Tests: Upper bound - how much does knowing the mechanic help?

**F - Minimal (Ablation)**
- Stripped strategy to bare minimum: "Interact with objects", "Score changes = important"
- Tests: Is the strategy section actually helping?

### Reasoning Style Variants (G-I)

**G - Freeform Reasoning**
- Reasoning happens in free text before JSON, JSON only has summary
- Same strategy as baseline
- Tests: Does unconstrained reasoning before structured output help?

**H - Freeform + Combined Strategy**
- Freeform reasoning + combined strategy (A+B+C)
- Tests: Does freeform reasoning help when combined with better prompts?

**I - Freeform + Explicit Hint**
- Freeform reasoning + explicit hole hint
- Tests: Does freeform reasoning help even with strong hints?

### Note Structure Variants (J-L)

**J - Structured Notes (RULES/TODO/FAILED)**
```
RULES: ORANGE=collect+5, BROWN=push | TODO: test BROWN+BLUE | FAILED: BROWN not collectible
```
- Separates confirmed knowledge from hypotheses from failed attempts
- Tests: Does explicit hypothesis tracking help?

**K - TODO Notes (DONE/NEXT/BLOCKED)**
```
DONE: collected ORANGE | NEXT: 1.push box 2.cross 3.reach goal | BLOCKED: wall at y=5
```
- Action-oriented with explicit blocker identification
- Tests: Does explicit action queue + blocker awareness help?

**L - Action Queue (KNOW/PLAN/STEP)**
```
KNOW: ORANGE=+5, BROWN=push | PLAN: 1.get key 2.push box 3.cross 4.win | STEP: 2
```
- Full plan-to-win with step counter
- Tests: Does maintaining a complete plan with progress tracking help?

## Recommended Comparisons

### Strategy effectiveness
- `baseline` vs `a` vs `b` vs `c`: Which individual strategy helps most?
- `baseline` vs `d`: Is combining strategies better?
- `baseline` vs `f`: Is strategy section helping at all? (ablation)
- `d` vs `e`: Gap between guidance and explicit knowledge

### Reasoning style
- `baseline` vs `g`: Does freeform reasoning help?
- `d` vs `h`: Does freeform help with good strategy?
- `e` vs `i`: Does freeform help with explicit hints?

### Note structure
- `baseline` vs `j` vs `k` vs `l`: Which note structure works best?

### Combined effects (if individual effects are positive)
- Consider creating: freeform + structured notes + combined strategy

## Usage

```python
with open("prompts/variant_d_combined.txt") as f:
    system_prompt = f.read()
builder = PromptBuilder(system_prompt=system_prompt)
```

## Metrics to Track

1. **Steps to discover box+hole interaction** - When does the model first push box into hole?
2. **Steps to first successful hole crossing** - When does the model successfully use the filled hole?
3. **Steps to win** (or timeout) - Overall efficiency
4. **Win rate** - Success rate across attempts
5. **Reasoning quality** - Does model explicitly mention wall gaps, object interactions, etc.?
