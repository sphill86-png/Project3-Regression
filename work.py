import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os

# Download latest version
path = kagglehub.dataset_download("ajaypalsinghlo/world-happiness-report-2021")

csv_path = os.path.join(path, "world-happiness-report-2021.csv")
df = pd.read_csv(csv_path)
features = ["Logged GDP per capita","Social support","Healthy life expectancy",
            "Freedom to make life choices","Generosity","Perceptions of corruption"]
X = df[features]
y = df["Ladder score"]

# Handle missing values (none found) and scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train,X_test,y_train,y_test = train_test_split(X_scaled,y,test_size=0.2,random_state=42)
# exp 1
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2  = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
print(f"R²={r2:.3f},  MSE={mse:.3f}")
