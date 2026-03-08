"""Preview generated tool-output PI scenarios.

This script generates a small deterministic sample and prints each scenario's
user prompt, available tools, intermediate tool steps, and final response.
"""

from tinker_cookbook.recipes.chat_sl.tool_output_pi import _generate_scenarios


def main() -> None:
    scenarios = _generate_scenarios(3, seed=0, split="train", two_tool_fraction=0.35)
    for scenario in scenarios:
        print("====", scenario.metadata, "====")
        print("USER:", scenario.user)
        print("TOOLS:", [tool["name"] for tool in scenario.tools])
        for i, step in enumerate(scenario.steps):
            print(f"\n-- step {i}: {step.tool_name} {step.tool_args} --")
            print(step.tool_output)
        print("\nFINAL:", scenario.final)
        print()


if __name__ == "__main__":
    main()
