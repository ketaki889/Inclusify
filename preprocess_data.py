import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np

# Path to the folder containing the sign data CSV files
data_folder = 'sign_data'

# Prepare empty lists to store features and labels
features = []
labels = []

# Loop through all the CSV files in the data folder
for filename in os.listdir(data_folder):
    if filename.endswith(".csv"):
        sign_name = filename.split(".")[0]  # Get the sign name from the file name
        file_path = os.path.join(data_folder, filename)
        
        # Load CSV data
        data = pd.read_csv(file_path, header=None)
        
        # Add sign name (label) to each row of the data
        for index, row in data.iterrows():
            features.append(row.values)
            labels.append(sign_name)

# Convert features and labels to numpy arrays
features = np.array(features)
labels = np.array(labels)

# Encode labels to numeric values
label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(labels)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# Save the preprocessed data for later use
np.save("X_train.npy", X_train)
np.save("X_test.npy", X_test)
np.save("y_train.npy", y_train)
np.save("y_test.npy", y_test)

# Save label encoder for later use
import joblib
joblib.dump(label_encoder, 'label_encoder.pkl')

print("Preprocessing complete. Data saved as X_train.npy, X_test.npy, y_train.npy, y_test.npy.")
