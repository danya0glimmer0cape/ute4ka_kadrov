import pandas as pd
import numpy as np

def generate_synthetic_data(n=1000, seed=42):
    np.random.seed(seed)
    departments = ["Backend", "Frontend", "Design", "HR"]
    
    data = pd.DataFrame({
        "employee_id": [f"E{i:04d}" for i in range(n)],
        "department": np.random.choice(departments, size=n),
        "num_projects": np.random.poisson(3, size=n) + 1,
        "avg_project_duration": np.random.uniform(1.0, 12.0, size=n),
        "sick_days_last_year": np.random.poisson(5, size=n),
        "num_events_participated": np.random.poisson(2, size=n),
        "tenure_years": np.random.exponential(scale=3, size=n),
    })
    
    risk_score = (
        0.3 * (data["num_projects"] / data["num_projects"].max()) +
        0.2 * (data["sick_days_last_year"] / (data["sick_days_last_year"].max() + 1)) +
        0.2 * (1 - np.tanh(data["tenure_years"] / 10)) +
        0.1 * (1 - data["num_events_participated"] / (data["num_events_participated"].max() + 1))
    )

    prob_leave = 1 / (1 + np.exp(-(risk_score * 3 - 1.5)))
    data["left"] = np.random.binomial(1, prob_leave)

    return data


if __name__ == "__main__":
    df = generate_synthetic_data(n=2000)
    df.to_csv("synthetic_employee_data.csv", index=False)
    print("Синтетические данные сохранены.")
