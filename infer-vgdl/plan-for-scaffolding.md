
## Prompt Structure

### System Prompt

```
# VGDL Game Agent

You are playing a grid-based video game. Your goal is to win the level by discovering the rules through trial and error.

## What You Know
- You control an avatar (always DARKBLUE) on a grid
- Objects are identified by color (e.g., ORANGE, BROWN, GREEN)
- Color determines behavior - all objects of the same color follow the same rules
- You don't know the rules in advance - you must infer them from observations

## Actions Available
- `up`, `down`, `left`, `right` - Move avatar in that direction
- `action` - Use ability (fire projectile, if available)
- `wait` - Do nothing for one tick

## What You See Each Turn

### LAST K ACTIONS
Recent action outcomes in format:
[N] ACTION ->  ||

Examples:
- `[1] RIGHT -> avatar moved (3,3)->(4,3)` - simple move
- `[2] RIGHT -> avatar moved (3,3)->(4,3) pushing obj_8 (BROWN) (4,3)->(5,3)` - pushed object
- `[3] RIGHT -> avatar moved (3,3)->(4,3) collecting obj_7 (ORANGE), +5` - collected item
- `[4] RIGHT -> avatar blocked by obj_5 (DARKGRAY)` - movement blocked
- `[5] UP -> avatar moved (2,3)->(2,2), touched obj_4 (GOLD), avatar died, -1 [LOSE]` - death
- `[6] ACTION -> avatar fired WHITE projectile RIGHT, hit obj_4 (PINK), both removed, +2` - projectile
- `[7] WAIT -> no action || obj_4 (GOLD) moved (5,5)->(4,5); obj_15 (RED) spawned at (1,1)` - world events

The `||` separator divides your action's result from independent world events (NPC movements, spawns, NPC-NPC interactions).

### CURRENT STATE
- Avatar position and facing direction
- Current score
- List of all objects with IDs, colors, and positions

## Response Format
Respond with valid JSON only:
```json
{
  "reasoning": "<step-by-step thinking about current situation, max 3 sentences>",
  "note_to_self": "<bullet points of inferred rules and hypotheses, max 7 items, max 15 words each>",
  "commitment": "<current goal or what you're testing, max 80 chars>",
  "action": "<up|down|left|right|action|wait>"
}

Strategy Tips

- Explore systematically to discover interactions
- Track which color combinations you've tested
- Note score changes - they indicate important interactions
- If stuck, try interacting with untested object colors
- Your note_to_self carries forward - use it to remember discoveries
- Your commitment helps maintain multi-step plans across turns

Win/Lose

- [WIN] appears when you complete the level
- [LOSE] appears when you fail (death, timeout, or other condition)
- After losing, you may restart - use your notes to avoid repeating mistakes

## On Death
If you die, the level restarts. Your `note_to_self` persists - use it to avoid the same mistakes.

```

### User Prompt Template
used for single turn dialogues with updated context in each turn

#### Example
```
# STEP 8

## LAST 7 ACTIONS:
[7] LEFT -> avatar moved (5,4)->(4,4), touched obj_11 (GOLD), avatar died, -1 [LOSE]
[6] WAIT -> no action || obj_11 (GOLD) moved (4,3)->(4,4); obj_12 (PINK) moved (7,7)->(7,6)
[5] UP -> avatar blocked by obj_5 (DARKGRAY wall) || obj_11 (GOLD) moved (4,2)->(4,3)
[4] RIGHT -> avatar moved (4,4)->(5,4) collecting obj_7 (ORANGE), +5 || obj_6 (RED) touched obj_9 (BLACK), RED became GOLD
[3] ACTION -> avatar fired WHITE projectile RIGHT, hit obj_4 (PINK), both removed, +2 || obj_11 (GOLD) moved (5,2)->(4,2)
[2] DOWN -> avatar moved (4,3)->(4,4) || obj_11 (GOLD) moved (6,2)->(5,2); obj_15 (RED) spawned at (1,1)
[1] RIGHT -> avatar moved (3,3)->(4,3) pushing obj_8 (BROWN) (4,3)->(5,3)

## CURRENT STATE:
Grid: WxH
Avatar at (1, 1)
Inventory: ORANGE
Score: 15
Objects:
- obj_5 ORANGE at (2,1)
- obj_7 BROWN at (5,6)
- obj_9 GREEN at (7,7)
Walls at: (0-3, 0), (5, 2-4)

## NOTE TO SELF (from previous STEP):
- BROWN can be pushed
- DARKGRAY walls block everything
- ORANGE might be key (not tested yet)

## COMMITMENT (from previous):
Push BROWN box toward hole at (5,6)

## AVAILABLE OPTIONS:
1. LEFT
2. UP
3. RIGHT
4. DOWN
5. ACTION
6. WAIT

---
respond in JSON:

{
  "reasoning": "Box at (5,3), hole at (5,6). Need to get below box and push down.",
  "note_to_self": "- BROWN can be pushed\n- DARKGRAY walls block\n- ORANGE might be key",
  "commitment": "Moving to (5,4) to push box down",
  "action": "right"
}
```

#### Explanations:

The scaffolding carries forward to the next STEP:
- note_to_self -> next prompt's "NOTE TO SELF (from previous)"
- commitment -> next prompt's "COMMITMENT (from previous)"


**IMPORTANT: The LAST <K> ACTIONS section logs the following atomic interactions**
While interpreting the raw inputs is biasing the LLM because we are narrowing how the pixel space can be interpreted,
this level of interpretation helps keeping the NOTE TO SELF section be used for useful takeaways.
In each interaction we report the following possible outcomes:

  Movement (UP/DOWN/LEFT/RIGHT)
  ┌──────────────────┬─────────────────────────────┬──────────────────────────────────────────────────────────────────────────┐
  │     Outcome      │         Description         │                               Example Log                                │
  ├──────────────────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────────────┤
  │ MOVE             │ Avatar moved to empty cell  │ RIGHT -> moved (3,3)->(4,3)                                              │
  ├──────────────────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────────────┤
  │ BLOCKED          │ Wall or immovable           │ RIGHT -> blocked by obj_5 (DARKGRAY)                                     │
  ├──────────────────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────────────┤
  │ COLLECT          │ Item disappeared on contact │ RIGHT -> moved (3,3)->(4,3), obj_7 (ORANGE) removed, +5                  │
  ├──────────────────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────────────┤
  │ PUSH             │ Pushed movable object       │ RIGHT -> moved (3,3)->(4,3), obj_8 (BROWN) pushed (4,3)->(5,3)           │
  ├──────────────────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────────────┤
  │ PUSH_BLOCKED     │ Object couldn't move        │ RIGHT -> blocked, obj_8 (BROWN) blocked by wall                          │
  ├──────────────────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────────────┤
  │ TRANSFORM        │ Object changed color        │ RIGHT -> moved (3,3)->(4,3), obj_9 (RED) became (GOLD)                   │
  ├──────────────────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────────────┤
  │ DEATH            │ Avatar died                 │ RIGHT -> moved (3,3)->(4,3), avatar died (touched obj_6 BLUE), -5 [LOSE] │
  ├──────────────────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────────────┤
  │ CONDITIONAL      │ Gated interaction           │ RIGHT -> moved (3,3)->(4,3), obj_3 (GREEN) removed [WIN]                 │
  ├──────────────────┼─────────────────────────────┼──────────────────────────────────────────────────────────────────────────┤
  │ CONDITIONAL_FAIL │ Gate not satisfied          │ RIGHT -> blocked by obj_3 (GREEN) or -> moved, nothing happened          │
  └──────────────────┴─────────────────────────────┴──────────────────────────────────────────────────────────────────────────┘
  ACTION (fire/use)
  ┌──────────────┬───────────────────────────────┬─────────────────────────────────────────────────────────────────┐
  │   Outcome    │          Description          │                           Example Log                           │
  ├──────────────┼───────────────────────────────┼─────────────────────────────────────────────────────────────────┤
  │ FIRE         │ Projectile spawned            │ ACTION -> fired WHITE projectile heading RIGHT                  │
  ├──────────────┼───────────────────────────────┼─────────────────────────────────────────────────────────────────┤
  │ HIT_ENEMY    │ Projectile killed something   │ ACTION -> WHITE projectile hit obj_4 (PINK), both removed, +2   │
  ├──────────────┼───────────────────────────────┼─────────────────────────────────────────────────────────────────┤
  │ HIT_WALL     │ Projectile hit wall           │ ACTION -> WHITE projectile hit wall, removed                    │
  ├──────────────┼───────────────────────────────┼─────────────────────────────────────────────────────────────────┤
  │ DESTROY_WALL │ Projectile destroyed wall     │ ACTION -> BROWN projectile hit obj_12 (GRAY wall), wall removed │
  ├──────────────┼───────────────────────────────┼─────────────────────────────────────────────────────────────────┤
  │ NO_EFFECT    │ Avatar can't shoot / cooldown │ ACTION -> nothing happened                                      │
  └──────────────┴───────────────────────────────┴─────────────────────────────────────────────────────────────────┘
  WAIT
  ┌────────────────┬────────────────────────────┬──────────────────────────────────────────────────────────┐
  │    Outcome     │        Description         │                       Example Log                        │
  ├────────────────┼────────────────────────────┼──────────────────────────────────────────────────────────┤
  │ IDLE           │ Nothing changed            │ WAIT -> no change                                        │
  ├────────────────┼────────────────────────────┼──────────────────────────────────────────────────────────┤
  │ NPC_MOVED      │ NPCs changed position      │ WAIT -> obj_4 (GOLD) moved (5,5)->(5,4)                  │
  ├────────────────┼────────────────────────────┼──────────────────────────────────────────────────────────┤
  │ SPAWN          │ New object appeared        │ WAIT -> obj_15 (RED) spawned at (2,1)                    │
  ├────────────────┼────────────────────────────┼──────────────────────────────────────────────────────────┤
  │ EXTERNAL_EVENT │ Something happened to NPCs │ WAIT -> obj_6 (RED) touched obj_7 (BLACK), became (GOLD) │
  └────────────────┴────────────────────────────┴──────────────────────────────────────────────────────────┘
  Game Events (appended to any action)
  ┌───────┬─────────────────────────────────────┐
  │ Event │               Example               │
  ├───────┼─────────────────────────────────────┤
  │ WIN   │ [WIN] Level 0 complete              │
  ├───────┼─────────────────────────────────────┤
  │ LOSE  │ [LOSE] avatar died / [LOSE] timeout │
  ├───────┼─────────────────────────────────────┤
  │ LEVEL │ [LEVEL] Now on level 1              │
  └───────┴─────────────────────────────────────┘



### TODOs for later:
- [ ] If task is too difficult add OBSERVATION LOG, maintained by the scaffolding.
      This biases what the model should definitely pay attention to and removes the responsibility of correct inference
      I.e. Add this section to the user prompt:
  ```
   ## OBSERVATIONS LOG:
  - [COLLECT] avatar + ORANGE -> removed, +5
  - [TRANSFORM] RED + BLACK -> RED became GOLD
  - [TRANSFORM] GOLD + avatar -> avatar died, -1 [LOSE]
  - [PUSH] avatar + BROWN -> BROWN moved forward
  - [BLOCK] avatar + PINK -> blocked
  - [BLOCK] BROWN + PINK -> blocked
  - [DESTROY] WHITE projectile + ORANGE enemy -> both removed, +2
  - [SPAWN] PURPLE spawner -> new RED appeared
  - [CONDITIONAL] avatar + GREEN goal -> removed (required: ORANGE) [WIN]
  - [LEVEL] Level 0 complete. Now on level 1.
  ```
