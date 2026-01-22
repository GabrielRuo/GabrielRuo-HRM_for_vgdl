from src.llm_eval import ScaffoldingAgent

agent = ScaffoldingAgent('bait_vgfmri4')
agent._register_and_make_env(0)
obs, info = agent.env.unwrapped.reset()
state = info['state']

def step(action):
    global state, info
    actions = {'u': 0, 'd': 1, 'l': 2, 'r': 3, 'w': 4, 'a': 5}
    a = actions.get(action, action)
    prev = state
    img, reward, done, _, info = agent.env.unwrapped.step(a)
    state = info['state']
    events = info.get('events_triggered', [])
    log = agent.event_logger.log_action(1, a, prev, state, events, reward, False, False, 0, 0)
    print(log)
    agent.env.render()

def show():
    print(agent.state_formatter.format_state(state, score=0, reward=0))

print('Commands: step(\"r\"), step(\"l\"), step(\"u\"), step(\"d\"), show()')
show()
