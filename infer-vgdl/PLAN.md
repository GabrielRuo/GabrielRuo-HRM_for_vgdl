# Claude Code Prompt – Scaffolding Generator for LLM Goal Proposal + Planner Executor


You are an expert system tasked with generating **scaffolding code** for a dynamic grid environment (VGDL-style games).
We are building an eval script for LLMs that can play the VGDL games.

Since the raw grid representation would be too costly and use up all the context very quickly, we need to provide a little bit of scaffolding.

In the initial prompt represent the initial grid in an object centric representation.
Walls, and different coloured objects are all added to the representation with absolute coordinates.
We prompt the model to tell us which position to go next and from which direction to approach the position.
The scaffolding should find the shortest path to the position and start executing step by step, if necessary replanning, recording anything that changes.
There are three outcomes after prompting the LLM:
1. completion: the avatar arrived at the requested position
2. invalid request: no path exists at request time
3. interrupt: during execution the game was lost / won or no path to the goal doesn't exist anymore we report the outcome, path replanning during execution if happened and the diffs per timestep.

What I was thinking is:
1) A structured **planner** that:
   - uses the VGDL gym environment @src/game/game.py
   - Uses an LLM (prompting interface) to:
      - reason about the best next step.
      - propose a **target goal** defined by:
         * target cell coordinates (x,y)
         * required approach direction (below, above, from left, from right)
   - Validates the LLM goal response for format and feasibility OR asks the LLM in multiple turns (whichever you think is better!)

2) A deterministic **executor** that:
   - Computes the shortest path to the goal using environment obstacles.
   - Runs a step-by-step execution loop with interrupts from:
      * environment diffs per frame
      * invalid path mid-execution
      * success or failure signals
   - Reports outcomes and timestep diffs.

3) A **reporting and diff logger** that captures:
   - whether path planning succeeded initially
   - each replanning event
   - interrupts during execution
   - completion at target

You must output:
- A complete scaffolding module with clear separation of:
  * state ingestion/parsing
  * LLM planner interface + prompt builder
  * shortest path planner
  * step-by-step execution monitor
  * interrupt conditions
  * structured outcome reporting
