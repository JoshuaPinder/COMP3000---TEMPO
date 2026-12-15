
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from backend.machine_learning.rule_based_classifier import (
    RuleBasedClassifier
)


class ModelTrainer:
    """
    Creates and evaluates classification models
    for musical timing behaviour.
    """

    def __init__(self, random_state=42):

        self.random_state = random_state

    def create_models(self):

        return {
            "Dummy Classifier": DummyClassifier(
                strategy="most_frequent"
            ),

            "Rule-Based Classifier": (
                RuleBasedClassifier()
            ),

            "Logistic Regression": Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(
                    max_iter=2000,
                    random_state=self.random_state
                ))
            ]),

            "Decision Tree": DecisionTreeClassifier(
                random_state=self.random_state
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                random_state=self.random_state,
                n_jobs=-1
            ),

            "Support Vector Machine": Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", SVC(
                    kernel="rbf",
                    C=1.0,
                    random_state=self.random_state
                ))
            ]),

            "Neural Network": Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=500,
                    random_state=self.random_state
                ))
            ])
        }

    def cross_validate_model(self, model, X, y):

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=self.random_state
        )

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "precision": "precision_macro",
                "recall": "recall_macro",
                "f1": "f1_macro"
            },
            n_jobs=1,
            error_score="raise"
        )

        return {
            "cv_accuracy": scores[
                "test_accuracy"
            ].mean(),

            "cv_precision": scores[
                "test_precision"
            ].mean(),

            "cv_recall": scores[
                "test_recall"
            ].mean(),

            "cv_f1": scores[
                "test_f1"
            ].mean(),

            "cv_f1_std": scores[
                "test_f1"
            ].std(),

            "mean_fit_time": scores[
                "fit_time"
            ].mean()
        }
