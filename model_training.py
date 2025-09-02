import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import joblib

df=pd.read_csv('data/weatherHistory.csv')
print(df.head())
print(df.columns) 

df.rename(columns={                       # Rename for simplicity
    'Temperature (C)': 'Temperature',
    'Apparent Temperature (C)': 'Apparent_Temperature',
    'Formatted Date': 'Date'
}, inplace=True)

#removing null data
#df = df.dropna(subset=['Precip Type']) 
df['Precip Type'].fillna('Unknown', inplace=True)
print(df.isnull().sum()) 

#converting date to formats
df['Date'] = pd.to_datetime(df['Date'], errors='coerce',utc=True)
df=df.dropna(subset=['Date'])

df['Day'] = df['Date'].dt.day
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year

print(df[['Date','Day','Month','Year']].head())
print(df.dtypes)  

#-------------------------

#  Create lag feature (previous day's temperature)
df['Temp_Yesterday'] = df['Temperature'].shift(1)
df = df.dropna()  # Drop first row with NaN in Temp_Yesterday


# Step 7: Prepare features (X) and target (y)
X = df[['Day', 'Month', 'Year', 'Temp_Yesterday']]
y = df['Temperature']

# 8. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 9. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 10. Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"Model trained! Mean Absolute Error: {mae:.2f} °C")

# 11. Save model
joblib.dump(model, "weather_model.pkl")
print("✅ Model saved as weather_model.pkl")
