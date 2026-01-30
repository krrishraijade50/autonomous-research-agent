from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Simple in-memory store for results
RESULTS = {}


def execute_step(step):
    tool = step.get("tool")
    description = step.get("step").lower()

    if tool == "ml|training":
        # Load dataset
        X, y = load_breast_cancer(return_X_y=True)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Detect optimizer
        if "sgd" in description:
            model = SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3)
            optimizer = "SGD"

        elif "adam" in description:
            model = MLPClassifier(
                hidden_layer_sizes=(50,),
                solver="adam",
                max_iter=500,
                random_state=42
            )
            optimizer = "Adam"

        else:
            return "Unknown optimizer requested."

        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))

        RESULTS[optimizer] = acc
        return f"{optimizer} model trained. Accuracy: {acc:.4f}"

    elif tool == "analysis":
        if "compare" in description and len(RESULTS) == 2:
            sgd_acc = RESULTS.get("SGD")
            adam_acc = RESULTS.get("Adam")

            better = "Adam" if adam_acc > sgd_acc else "SGD"
            return (
                f"Comparison complete:\n"
                f"SGD Accuracy = {sgd_acc:.4f}\n"
                f"Adam Accuracy = {adam_acc:.4f}\n"
                f"Better optimizer on this dataset: {better}"
            )

        return f"Analyzing step: {step['step']}"

    else:
        return f"Tool {tool} not implemented yet"
