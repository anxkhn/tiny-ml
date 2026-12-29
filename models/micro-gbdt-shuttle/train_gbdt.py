from sklearn.ensemble import GradientBoostingClassifier

from common import export, shuttle

x, y = shuttle()
model = GradientBoostingClassifier(
    n_estimators=5, max_depth=3, learning_rate=0.5, random_state=42, init="zero"
).fit(x, y)


def emit(t, i=0):
    if t.feature[i] < 0:
        return str(round(100 * t.value[i, 0, 0]))
    left, right = emit(t, t.children_left[i]), emit(t, t.children_right[i])
    return f"({left} if x[{t.feature[i]}]<={int(t.threshold[i] // 1)} else {right})"


# Positive learning rate cancels in the sign decision. Integer inputs allow floor thresholds.
expr = "+".join(emit(e.tree_) for e in model.estimators_[:, 0])
export("gbdt", f"def predict(x):return int({expr}>0)\n")
