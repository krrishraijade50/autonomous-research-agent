from dotenv import load_dotenv
load_dotenv()

import json
from agents.planner import plan_research
from agents.executor import execute_step
from agents.critic import critique

GOAL = "Compare Adam vs SGD optimizers on a small classification dataset"

print("\n🔹 Research Goal:")
print(GOAL)

plan = plan_research(GOAL)
print("\n🧠 Planner Output:")
print(plan)

steps = json.loads(plan)

for i, step in enumerate(steps):
    print(f"\n▶ Step {i+1}: {step['step']}")
    result = execute_step(step)
    print("Result:", result)

    feedback = critique(result)
    print("🧐 Critic:", feedback)
