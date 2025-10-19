import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import kagglehub
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

path = kagglehub.dataset_download("ajaypalsinghlo/world-happiness-report-2021")

df = pd.read_csv(path + "/world-happiness-report-2021.csv")

def run(df):
    X = df[[
        "Logged GDP per capita","Social support","Healthy life expectancy",
        "Freedom to make life choices","Generosity","Perceptions of corruption"
    ]]
    y = df["Ladder score"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    plt.figure(figsize=(6,6))
    sns.scatterplot(x=y_test, y=y_pred)
    plt.xlabel("Actual Happiness (Ladder score)")
    plt.ylabel("Predicted Happiness")
    plt.title("Linear Regression: Predicted vs Actual")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')  
    plt.show()

    return {"model":"LinearRegression","rmse":rmse,"r2":r2}

print(run(df))
