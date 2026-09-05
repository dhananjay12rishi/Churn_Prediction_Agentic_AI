from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier


RANDOM_STATE = 42


def build_models():
    """
    Create the five ML models used in the project.
    """

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "SVM (RBF)": SVC(
            kernel="rbf",
            probability=True,
            random_state=RANDOM_STATE
        ),

        "MLP Neural Network": MLPClassifier(
            hidden_layer_sizes=(100,),
            max_iter=500,
            random_state=RANDOM_STATE,
            early_stopping=True
        )
    }

    return models