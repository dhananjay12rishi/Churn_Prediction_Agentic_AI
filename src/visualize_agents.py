import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = "results/agentic"


def plot_agent_comparison():
    data = pd.read_csv(
        f"{RESULTS_DIR}/agent_comparison.csv"
    )

    plt.figure(figsize=(9, 6))

    plt.bar(
        data["Agent"],
        data["AverageRewardPerCustomer"]
    )

    plt.ylabel("Average Reward per Customer")
    plt.title("Agent Economic Performance")
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/agent_reward_comparison.png",
        dpi=300
    )

    plt.close()


def plot_bandit_learning():
    data = pd.read_csv(
        f"{RESULTS_DIR}/bandit_learning_history.csv"
    )

    plt.figure(figsize=(9, 6))

    plt.plot(
        data["Episode"],
        data["AverageRewardPerCustomer"]
        if "AverageRewardPerCustomer" in data.columns
        else data["AverageReward"],
        marker="o"
    )

    plt.xlabel("Episode")
    plt.ylabel("Average Reward")
    plt.title("Contextual Bandit Learning Curve")
    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/bandit_learning_curve.png",
        dpi=300
    )

    plt.close()


def plot_discount_distribution():
    agents = {
        "Rule-Based":
            "rule_based_decisions.csv",
        "Optimization":
            "optimization_decisions.csv",
        "Contextual Bandit":
            "contextual_bandit_decisions.csv"
    }

    distributions = {}

    for agent, filename in agents.items():

        data = pd.read_csv(
            f"{RESULTS_DIR}/{filename}"
        )

        distributions[agent] = (
            data["Discount"]
            .value_counts()
            .sort_index()
        )

    distribution_data = pd.DataFrame(
        distributions
    ).fillna(0)

    distribution_data.index = (
        distribution_data.index * 100
    ).astype(int).astype(str) + "%"

    distribution_data.plot(
        kind="bar",
        figsize=(9, 6)
    )

    plt.xlabel("Discount")
    plt.ylabel("Number of Customers")
    plt.title("Discount Allocation by Agent")
    plt.xticks(rotation=0)
    plt.legend(title="Agent")
    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/discount_distribution.png",
        dpi=300
    )

    plt.close()


def main():

    print("\n" + "=" * 70)
    print("AGENTIC VISUALIZATION")
    print("=" * 70)

    plot_agent_comparison()
    print("Created agent_reward_comparison.png")

    plot_bandit_learning()
    print("Created bandit_learning_curve.png")

    plot_discount_distribution()
    print("Created discount_distribution.png")

    print("\nVisualization completed successfully.")


if __name__ == "__main__":
    main()