from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from catboost import CatBoostClassifier
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
import joblib
import os


def train_knn(X_train, y_train, n_neighbors=5):
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(X_train, y_train)
    return knn

def train_random_forest(X_train, y_train):
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf.fit(X_train, y_train)
    return rf

def train_svm(X_train, y_train):
    svm = SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42)
    svm.fit(X_train, y_train)
    return svm

def optimize_knn(X_train, y_train):
    param_grid = {'n_neighbors': [3, 5, 7, 9]}
    grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, scoring='f1')
    grid.fit(X_train, y_train)
    print(f"Best KNN params: {grid.best_params_}")
    return grid.best_estimator_

def optimize_svm(X_train, y_train):
    param_grid = {'C': [0.1, 1, 10], 'gamma': ['scale', 0.01, 0.001]}
    grid = GridSearchCV(SVC(kernel='rbf', probability=True, class_weight='balanced'), param_grid, cv=5, scoring='f1')
    grid.fit(X_train, y_train)
    print(f"Best SVM params: {grid.best_params_}")
    return grid.best_estimator_

def optimize_random_forest(X_train, y_train):
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    grid = GridSearchCV(
        RandomForestClassifier(class_weight='balanced', random_state=42),
        param_grid,
        cv=5,
        scoring='f1',
        n_jobs=-1
    )
    grid.fit(X_train, y_train)
    print(f"Best Random Forest params: {grid.best_params_}")
    return grid.best_estimator_

def train_catboost(X_train, y_train):
    cat = CatBoostClassifier(
        verbose=0,
        random_state=42,
        auto_class_weights='Balanced'
    )
    cat.fit(X_train, y_train)
    return cat

def train_voting_classifier(X_train, y_train):
    clf1 = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    clf2 = SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42)
    clf3 = SGDClassifier(loss='log_loss', max_iter=1000, class_weight='balanced', random_state=42)

    voting = VotingClassifier(
        estimators=[
            ('lr', clf1),
            ('svc', clf2),
            ('sgd', clf3)
        ],
        voting='soft'
    )
    voting.fit(X_train, y_train)
    return voting

def train_stacking_classifier(X_train, y_train):
    base_models = [
        ('lr', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)),
        ('svc', SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42)),
        ('sgd', SGDClassifier(loss='log_loss', max_iter=1000, class_weight='balanced', random_state=42)),
    ]
    meta_model = LogisticRegression(max_iter=1000, random_state=42)

    stacking = StackingClassifier(
        estimators=base_models,
        final_estimator=meta_model,
        passthrough=True,
        cv=5
    )
    stacking.fit(X_train, y_train)
    return stacking


def save_model(model, name):
    os.makedirs("models", exist_ok=True)
    path = f"models/{name}.pkl"
    joblib.dump(model, path)
    print(f"Model saved: {path}")

def load_model(name):
    path = f"models/{name}.pkl"
    if os.path.exists(path):
        print(f"Loading model: {path}")
        return joblib.load(path)
    else:
        print(f"Model file not found: {path}")
        return None
