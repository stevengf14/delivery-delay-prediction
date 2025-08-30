import pandas as pd
import numpy as np

# Simulate real-time delivery events
def generate_event():
    return {
        'distance_km': np.random.uniform(1, 100),
        'vehicle_type': np.random.choice(['truck', 'van']),
        'hour_of_day': np.random.randint(0, 24)
    }

data = [generate_event() for _ in range(500)]
df = pd.DataFrame(data)
df.to_csv("deliveries.csv", index=False)
