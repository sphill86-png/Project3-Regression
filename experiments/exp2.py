from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import kagglehub
import pandas as pd

path = kagglehub.dataset_download("ajaypalsinghlo/world-happiness-report-2021")
df = pd.read_csv(path + "/world-happiness-report-2021.csv")

numeric = [
    "Logged GDP per capita", "Social support", "Healthy life expectancy",
    "Freedom to make life choices", "Generosity", "Perceptions of corruption"
]
cat = ["Regional indicator"]

X = df[numeric + cat]
y = df["Ladder score"]

preproc = ColumnTransformer([
    ("num", Pipeline([("scale", StandardScaler())]), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat)
])

ridge_pipe = Pipeline([
    ("prep", preproc),
    ("model", Ridge(alpha=1.0))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
ridge_pipe.fit(X_train, y_train)
y_pred = ridge_pipe.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.3f}")
print(f"R2: {r2:.3f}")
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual Happiness (Ladder score)")
plt.ylabel("Predicted Happiness")
plt.title("Ridge Regression: Predicted vs Actual")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.show()






