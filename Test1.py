import os
import logging
import sys
from stable_baselines3 import PPO

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
    stream=sys.stdout
)

MODEL_PATH = "ppo_agriculture_model1.zip"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

try:
    ppo_model = PPO.load(MODEL_PATH)
    logging.info(f"Successfully loaded PPO model from {MODEL_PATH}")
except Exception as e:
    logging.error(f"Failed to load model: {e}")

#################################### Context-Aware Temporal-Adaptive Clustering Generative Adversarial Networks ####################################

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import euclidean
import pandas as pd


# 1. Data Preprocessing and Context-Aware Normalization
class ContextAwareNormalizer:
    def __init__(self, crop_specific_means, crop_specific_stds):
        self.crop_means = crop_specific_means
        self.crop_stds = crop_specific_stds

    def normalize(self, data, crop_type):
        mean = self.crop_means.get(crop_type, 0.5)  # Default values
        std = self.crop_stds.get(crop_type, 0.1)
        return (data - mean) / std


# 2. Context-Aware Temporal-Adaptive Generative Adversarial Network
class Generator(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()  # Tanh ensures output is scaled between -1 and 1
        )

    def forward(self, z, context, temporal_factor):
        input_data = torch.cat((z, context, temporal_factor), dim=1)  # Concatenating all inputs
        return self.model(input_data)


class Discriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # Output probability of being real
        )

    def forward(self, x):
        return self.model(x)


# 3. Temporal-Adaptive Clustering
class TemporalAdaptiveClustering:
    def __init__(self, n_clusters):
        self.n_clusters = n_clusters

    def temporal_distance(self, x1, x2, t1, t2, context1, context2, alpha=0.5, beta=0.3, gamma=0.2):
        feature_dist = euclidean(x1, x2)
        time_dist = abs(t1 - t2)
        context_dist = euclidean(context1, context2)
        return alpha * feature_dist + beta * time_dist + gamma * context_dist

    def cluster_data(self, data, timestamps, contexts):
        # Using KMeans for clustering based on numerical data + context
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42)
        labels = kmeans.fit_predict(data)
        centroids = kmeans.cluster_centers_
        return labels, centroids


# 4. Cluster Evaluation and Refinement
class ClusterEvaluator:
    def __init__(self):
        pass

    def intra_cluster_variance(self, clusters, centroids):
        variances = []
        for i, cluster in clusters.items():
            cluster_points = np.array(cluster)
            centroid = centroids[i]
            variance = np.mean(np.linalg.norm(cluster_points - centroid, axis=1))  # Mean distance to centroid
            variances.append(variance)
        return np.mean(variances)


# Sample Execution
if __name__ == "__main__":
    # Assuming the dataset has been loaded and preprocessed appropriately
    # Dataset simulation for demonstration (please load the actual dataset as per your setup)

    # Check if CSV file exists, if not create sample data
    csv_path = 'updated_irrigation_smart_agriculture.csv'
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found. Using sample data for demonstration.")
        # Create sample data
        data = pd.DataFrame({
            'Timestamp': pd.date_range('2024-01-01', periods=100, freq='D'),
            'Crop_Type': np.random.choice(['Wheat', 'Tomato', 'Maize'], 100),
            'Soil_Moisture_%': np.random.uniform(20, 80, 100),
            'Temperature_C': np.random.uniform(15, 35, 100),
            'Humidity_%': np.random.uniform(40, 90, 100),
            'pH_Level': np.random.uniform(5.5, 7.5, 100),
            'Organic_Matter_%': np.random.uniform(1, 5, 100),
            'Soil_Temperature_C': np.random.uniform(10, 30, 100),
            'Water_Level_mm': np.random.uniform(30, 100, 100),
            'Predicted_Yield_kg_per_hectare': np.random.uniform(2000, 5000, 100),
            'Fertilizer_Amount_kg_per_hectare': np.random.uniform(50, 200, 100),
            'Soil_Texture': np.random.choice(['Clay', 'Loam', 'Sandy'], 100),
            'Weather': np.random.choice(['Sunny', 'Cloudy', 'Rainy'], 100),
            'Zone': np.random.choice(['A', 'B', 'C'], 100),
            'Latitude': np.random.uniform(30, 40, 100),
            'Pest_Disease_Status': np.random.choice(['Healthy', 'Affected'], 100)
        })
    else:
        data = pd.read_csv(csv_path)

    # Data normalization (context-aware)
    crop_means = {"Wheat": 0.5, "Tomato": 0.6, "Maize": 0.55}  # Example crop means
    crop_stds = {"Wheat": 0.1, "Tomato": 0.15, "Maize": 0.12}  # Example crop stds
    normalizer = ContextAwareNormalizer(crop_means, crop_stds)

    # Normalize numerical data for crops
    numerical_cols = ["Soil_Moisture_%", "Temperature_C", "Humidity_%", "pH_Level", "Organic_Matter_%",
                      "Soil_Temperature_C", "Water_Level_mm", "Predicted_Yield_kg_per_hectare",
                      "Fertilizer_Amount_kg_per_hectare"]

    # Filter to only include columns that exist
    numerical_cols = [col for col in numerical_cols if col in data.columns]
    normalized_data = data[numerical_cols].values.copy()

    # Normalization based on crop type
    for i, crop in enumerate(data["Crop_Type"]):
        normalized_data[i] = normalizer.normalize(normalized_data[i], crop)

    # GAN Model Initialization
    latent_dim = 5
    context_dim = 4  # For categorical data: Soil_Texture, Irrigation_Method, etc.
    temporal_factor_dim = 3  # Temporal context (e.g., day of year, irrigation schedule, etc.)
    input_dim = latent_dim + context_dim + temporal_factor_dim
    hidden_dim = 20
    output_dim = len(numerical_cols)  # Matches the number of numerical features

    generator = Generator(input_dim, hidden_dim, output_dim)
    discriminator = Discriminator(output_dim, hidden_dim)

    # Generating Sample Data using GAN
    batch_size = 10
    z = torch.randn(batch_size, latent_dim)
    context = torch.randn(batch_size, context_dim)  # Contextual data (e.g., crop-specific info)
    temporal_factor = torch.randn(batch_size, temporal_factor_dim)  # Temporal factors (season, irrigation)

    generated_samples = generator(z, context, temporal_factor).detach().numpy()
    print("Generated Data Samples (First 5 rows):\n", generated_samples[:5])

    # Discriminator Evaluation
    real_data = torch.tensor(normalized_data[:batch_size], dtype=torch.float32)
    disc_real_output = discriminator(real_data).detach().numpy()
    disc_fake_output = discriminator(torch.tensor(generated_samples, dtype=torch.float32)).detach().numpy()
    print("Discriminator Output for Real Data (First 5 rows):\n", disc_real_output[:5])
    print("Discriminator Output for Generated Data (First 5 rows):\n", disc_fake_output[:5])

    # Clustering - FIXED VERSION
    clustering = TemporalAdaptiveClustering(n_clusters=5)

    # Check which context columns are available
    available_context_cols = []
    for col in ["Soil_Texture", "Irrigation_Method", "Weather", "Crop_Type"]:
        if col in data.columns:
            available_context_cols.append(col)

    # Use available context columns or create a dummy one if none exist
    if available_context_cols:
        # For categorical columns, we need to encode them numerically
        from sklearn.preprocessing import LabelEncoder

        context_data = data[available_context_cols].copy()

        # Encode categorical variables
        for col in available_context_cols:
            le = LabelEncoder()
            context_data[col] = le.fit_transform(data[col].astype(str))

        context_data = context_data.values
    else:
        context_data = np.zeros((len(data), 1))  # Dummy context if no columns found

    labels, centroids = clustering.cluster_data(normalized_data, data["Timestamp"].astype(str).values, context_data)
    print("Cluster Labels (First 10 rows):\n", labels[:10])
    print("Cluster Centroids:\n", centroids)

    # Cluster Evaluation
    clusters = {i: [] for i in range(5)}
    for idx, label in enumerate(labels):
        clusters[label].append(normalized_data[idx])

    evaluator = ClusterEvaluator()
    variance = evaluator.intra_cluster_variance(clusters, centroids)
    print("Intra-cluster Variance:", variance)

#################################### Contrastive Adaptive Multi-Channel Graph Attention Networks ####################################

import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. Multi-Channel Graph Representation
class MultiChannelGraph(nn.Module):
    def __init__(self, num_channels, num_nodes, feature_dim):
        super(MultiChannelGraph, self).__init__()
        self.num_channels = num_channels
        self.num_nodes = num_nodes
        self.feature_dim = feature_dim

        # Learnable parameters for edges
        self.edge_weights = nn.ParameterList(
            [nn.Parameter(torch.randn(num_nodes, num_nodes)) for _ in range(num_channels)]
        )

        # Make node features learnable
        self.node_features = nn.ParameterList(
            [nn.Parameter(torch.randn(num_nodes, feature_dim)) for _ in range(num_channels)]
        )

    def forward(self, channel_idx):
        # Return learnable node features and edge weights
        node_features = self.node_features[channel_idx]
        edge_weights = self.edge_weights[channel_idx]

        print(f"Channel {channel_idx} Node Features:\n", node_features)
        print(f"Channel {channel_idx} Edge Weights:\n", edge_weights)

        return node_features, edge_weights


# 2. Intra-Channel Attention Mechanism
class IntraChannelAttention(nn.Module):
    def __init__(self, feature_dim):
        super(IntraChannelAttention, self).__init__()
        # Learnable attention weights
        self.att_weight = nn.Parameter(torch.randn(feature_dim, 1))

    def forward(self, node_features, edge_weights):
        # Attention scores for each edge in the graph
        attention_scores = torch.matmul(node_features, self.att_weight)
        attention_scores = F.softmax(attention_scores, dim=0)

        # Display attention scores
        print("Attention Scores:\n", attention_scores)

        # Update node embeddings by multiplying features by the attention scores
        updated_node_features = torch.matmul(attention_scores.t(), node_features)

        # Display updated node features
        print("Updated Node Features:\n", updated_node_features)

        return updated_node_features


# 3. Cross-Channel Contrastive Learning
class CrossChannelContrastiveLearning(nn.Module):
    def __init__(self, feature_dim, temperature=0.1):
        super(CrossChannelContrastiveLearning, self).__init__()
        self.temperature = temperature
        self.fc = nn.Linear(feature_dim, feature_dim)

    def forward(self, node_embeddings_1, node_embeddings_2):
        # Normalize embeddings and apply contrastive loss
        normalized_embeddings_1 = F.normalize(node_embeddings_1, p=2, dim=1)
        normalized_embeddings_2 = F.normalize(node_embeddings_2, p=2, dim=1)

        print("Normalized Embeddings 1:\n", normalized_embeddings_1)
        print("Normalized Embeddings 2:\n", normalized_embeddings_2)

        logits = torch.matmul(normalized_embeddings_1, normalized_embeddings_2.t()) / self.temperature
        labels = torch.arange(logits.size(0)).long().to(logits.device)

        # Calculate and display contrastive loss
        loss = F.cross_entropy(logits, labels)
        print("Contrastive Loss:", loss.item())

        return loss


# 4. Aggregation of Multi-Dimensional Insights
class CAMCGAT(nn.Module):
    def __init__(self, num_channels, num_nodes, feature_dim):
        super(CAMCGAT, self).__init__()
        self.graph = MultiChannelGraph(num_channels, num_nodes, feature_dim)
        self.intra_attention = IntraChannelAttention(feature_dim)
        self.contrastive_learning = CrossChannelContrastiveLearning(feature_dim)

    def forward(self, channel_idx_1, channel_idx_2):
        # 4.1 Multi-Channel Graph Representation
        node_features_1, edge_weights_1 = self.graph(channel_idx_1)
        node_features_2, edge_weights_2 = self.graph(channel_idx_2)

        # 4.2 Intra-Channel Attention
        updated_node_features_1 = self.intra_attention(node_features_1, edge_weights_1)
        updated_node_features_2 = self.intra_attention(node_features_2, edge_weights_2)

        # 4.3 Cross-Channel Contrastive Learning
        contrastive_loss = self.contrastive_learning(updated_node_features_1, updated_node_features_2)

        # 4.4 Aggregation of Multi-Dimensional Insights
        aggregated_embeddings = (updated_node_features_1 + updated_node_features_2) / 2

        print("Aggregated Embeddings:\n", aggregated_embeddings)

        return aggregated_embeddings, contrastive_loss


# Example usage of the CAMC-GAT model
def run_example():
    num_channels = 2  # Example: 2 channels (e.g., soil moisture and temperature)
    num_nodes = 10  # Example: 10 nodes (clusters)
    feature_dim = 8  # Example: 8 feature dimensions for each node

    # Initialize the model
    model = CAMCGAT(num_channels, num_nodes, feature_dim)

    # Forward pass for a pair of channels (e.g., soil moisture and temperature)
    aggregated_embeddings, contrastive_loss = model(0, 1)

    print("Final Aggregated Embeddings:\n", aggregated_embeddings)
    print("Final Contrastive Loss:", contrastive_loss)


if __name__ == "__main__":
    run_example()

#################################### Hierarchical Action Space Proximal Policy Optimization  ####################################

import gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random


# ================================
# 1. Action Space Hierarchy Design
# ================================

class AgricultureEnv(gym.Env):
    def __init__(self):
        super(AgricultureEnv, self).__init__()

        # Define high-level and low-level action space
        self.high_level_actions = ['irrigate', 'fertilize', 'pest_control']
        self.low_level_actions = ['low', 'medium', 'high']  # Example: water volume or fertilizer dosage

        # Correct the action space to reflect combinations of high and low level actions
        self.action_space = gym.spaces.Discrete(
            len(self.high_level_actions) * len(self.low_level_actions))  # Combined action space

        # Observation: state features (soil moisture, temperature, pH, etc.)
        self.observation_space = gym.spaces.Box(low=0, high=1, shape=(6,), dtype=np.float32)
        self.state = np.random.rand(6)  # Initial state: random environmental factors (example)
        self.done = False
        self.steps = 0

    # Reset environment state
    def reset(self):
        self.state = np.random.rand(6)  # Reset state
        self.done = False
        self.steps = 0
        return self.state

    # Simulate one step in the environment
    def step(self, action):
        high_level_action_idx = action // len(self.low_level_actions)
        low_level_action_idx = action % len(self.low_level_actions)

        # Define effects of high-level and low-level actions
        high_level_action = self.high_level_actions[high_level_action_idx]
        low_level_action = self.low_level_actions[low_level_action_idx]

        # Example: Action effects
        if high_level_action == 'irrigate':
            irrigation_effect = 0.05 * (low_level_action_idx + 1)
            self.state[0] += irrigation_effect  # Increase soil moisture
        elif high_level_action == 'fertilize':
            fertilization_effect = 0.02 * (low_level_action_idx + 1)
            self.state[1] += fertilization_effect  # Increase nutrient levels

        # Reward function (for simplicity, focusing on yield optimization)
        reward = self.state[0] * self.state[1] - np.abs(
            self.state[2] - 0.8)  # Crop yield as a function of soil moisture & nutrients
        self.steps += 1
        if self.steps > 100:  # End of episode after 100 steps
            self.done = True

        return self.state, reward, self.done, {}

    # Render current state of the environment
    def render(self):
        print(f"State: {self.state}, Reward: {self.state[0] * self.state[1]}")


# ================================
# 2. State Representation with CAMC-GAT Embeddings
# ================================

class PPOAgent(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(PPOAgent, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, output_dim)
        self.optimizer = optim.Adam(self.parameters(), lr=0.0003)

    # Forward pass to generate action probabilities
    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        return torch.softmax(self.fc3(x), dim=-1)  # Output probabilities for actions

    # Choose action based on state
    def act(self, state):
        state_tensor = torch.FloatTensor(state)
        action_probs = self.forward(state_tensor)
        action = torch.multinomial(action_probs, 1).item()  # Sample action from the probability distribution
        return action, action_probs


# ================================
# 3. Policy Optimization with PPO
# ================================

class PPO:
    def __init__(self, agent, gamma=0.99, epsilon=0.2):
        self.agent = agent
        self.gamma = gamma
        self.epsilon = epsilon
        self.memory = deque(maxlen=1000)

    # Store the experience in memory
    def store(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    # Train the agent using PPO
    def train(self):
        if len(self.memory) < 2:
            return  # Not enough data to train yet

        batch = random.sample(self.memory, len(self.memory))
        states, actions, rewards, next_states, dones = zip(*batch)

        states_tensor = torch.FloatTensor(states)
        actions_tensor = torch.LongTensor(actions)
        rewards_tensor = torch.FloatTensor(rewards)
        next_states_tensor = torch.FloatTensor(next_states)

        old_action_probs = self.agent(states_tensor).gather(1, actions_tensor.unsqueeze(1))
        new_action_probs = self.agent(states_tensor).gather(1, actions_tensor.unsqueeze(1))

        # Calculate ratio between new and old action probabilities
        ratios = new_action_probs / (old_action_probs + 1e-6)
        advantages = rewards_tensor  # For simplicity, using rewards as advantages
        surrogate_loss = torch.min(ratios * advantages,
                                   torch.clamp(ratios, 1 - self.epsilon, 1 + self.epsilon) * advantages)

        # Compute loss and update the policy
        loss = -torch.mean(surrogate_loss)
        self.agent.optimizer.zero_grad()
        loss.backward()
        self.agent.optimizer.step()

        return loss.item()


# ================================
# 4. Reward Function Design for Agricultural Goals
# ================================

def train_ppo():
    env = AgricultureEnv()
    agent = PPOAgent(input_dim=6,
                     output_dim=env.action_space.n)  # Input: state (6), output: action (combined high-level & low-level)
    ppo = PPO(agent)

    episodes = 10
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        for t in range(100):  # Max steps per episode
            action, _ = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            ppo.store(state, action, reward, next_state, done)

            total_reward += reward
            state = next_state

            if done:
                break

        # Update policy after each episode
        loss = ppo.train()
        print(f"Episode: {episode + 1}, Total Reward: {total_reward}, Loss: {loss}")


if __name__ == "__main__":
    train_ppo()

import pandas as pd
from datetime import datetime, timedelta

# Try to load the dataset, create sample if not found
try:
    df = pd.read_csv('updated_irrigation_smart_agriculture.csv')

    # Convert Timestamp column to datetime immediately after loading
    if 'Timestamp' in df.columns:
        print(f"Original Timestamp dtype: {df['Timestamp'].dtype}")
        print(f"Sample Timestamp values: {df['Timestamp'].head()}")

        # Only convert if it's not already datetime
        if not pd.api.types.is_datetime64_any_dtype(df['Timestamp']):
            try:
                # Try DD-MM-YYYY HH:MM format first (based on error message)
                df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%m-%Y %H:%M', dayfirst=True)
                print("Successfully converted timestamps using format '%d-%m-%Y %H:%M'")
            except Exception as e1:
                print(f"Format 1 failed: {e1}")
                try:
                    # Try MM-DD-YYYY HH:MM format
                    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%m-%d-%Y %H:%M')
                    print("Successfully converted timestamps using format '%m-%d-%Y %H:%M'")
                except Exception as e2:
                    print(f"Format 2 failed: {e2}")
                    try:
                        # Try with dayfirst parameter
                        df['Timestamp'] = pd.to_datetime(df['Timestamp'], dayfirst=True)
                        print("Successfully converted timestamps using dayfirst=True")
                    except Exception as e3:
                        print(f"Format 3 failed: {e3}")
                        # Last resort - infer format
                        df['Timestamp'] = pd.to_datetime(df['Timestamp'], infer_datetime_format=True)
                        print("Successfully converted timestamps using infer_datetime_format")

        print(f"Final Timestamp dtype: {df['Timestamp'].dtype}")

except FileNotFoundError:
    print("CSV file not found. Using sample data.")
    df = pd.DataFrame({
        'Timestamp': pd.date_range('2024-01-01', periods=100, freq='D'),
        'Crop_Type': np.random.choice(['Wheat', 'Tomato', 'Maize'], 100),
        'Soil_Moisture_%': np.random.uniform(20, 80, 100),
        'Temperature_C': np.random.uniform(15, 35, 100),
        'Humidity_%': np.random.uniform(40, 90, 100),
        'pH_Level': np.random.uniform(5.5, 7.5, 100),
        'Predicted_Yield_kg_per_hectare': np.random.uniform(2000, 5000, 100),
        'Weather': np.random.choice(['Sunny', 'Cloudy', 'Rainy', 'Partly Cloudy'], 100),
        'Soil_Texture': np.random.choice(['Clay', 'Loam', 'Sandy'], 100),
        'Pest_Disease_Status': np.random.choice(['Healthy', 'Affected'], 100),
        'Zone': np.random.choice(['A', 'B', 'C'], 100),
        'Latitude': np.random.uniform(30, 40, 100),
        'Water_Level_mm': np.random.uniform(30, 100, 100)
    })


# Function to filter data for a specific crop type
def filter_data_by_crop(crop_type):
    crop_data = df[df['Crop_Type'] == crop_type]
    return crop_data


# Function to estimate crop yield and generate insights and recommendations
def estimate_yield_and_insights(crop_type):
    crop_data = filter_data_by_crop(crop_type)

    if crop_data.empty:
        return None, f"No data found for {crop_type}", []

    # Estimate yield (Placeholder code for a model-based estimate)
    # Example: Average yield in kg per hectare (can be replaced with a prediction model)
    estimated_yield = crop_data['Predicted_Yield_kg_per_hectare'].mean() / 1000  # Convert to tons per hectare

    # Predictive Insights: Weather and soil impact on yield
    average_temperature = crop_data['Temperature_C'].mean()
    average_soil_moisture = crop_data['Soil_Moisture_%'].mean()
    weather_condition = crop_data['Weather'].mode()[0] if not crop_data['Weather'].mode().empty else 'Unknown'
    soil_texture = crop_data['Soil_Texture'].mode()[0] if not crop_data['Soil_Texture'].mode().empty else 'Unknown'

    # Correlation between weather, moisture, and temperature with yield
    correlation_insights = f"Average Temperature: {average_temperature:.2f}°C, " \
                           f"Average Soil Moisture: {average_soil_moisture:.2f}%, " \
                           f"Weather Condition: {weather_condition}, " \
                           f"Soil Texture: {soil_texture}."

    # Recommendations based on weather and soil conditions
    recommendations = []
    if average_temperature > 30:
        recommendations.append("Consider enhanced irrigation and pest control to mitigate heat stress.")
    if average_soil_moisture < 30:
        recommendations.append("Increase irrigation frequency or improve soil moisture retention techniques.")
    if weather_condition in ['Cloudy', 'Partly Cloudy']:
        recommendations.append("Optimize photosynthesis with sufficient light exposure.")
    if soil_texture == 'Clay' and average_soil_moisture > 40:
        recommendations.append("Clay soils may retain excess moisture, consider improving drainage.")

    return estimated_yield, correlation_insights, recommendations


# Function to generate general alerts based on a given timeframe
def generate_general_alerts(timeframe_days=1):
    # Ensure Timestamp column is datetime type
    if not pd.api.types.is_datetime64_any_dtype(df['Timestamp']):
        print(f"Warning: Converting Timestamp in generate_general_alerts. Current dtype: {df['Timestamp'].dtype}")
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], dayfirst=True, errors='coerce')

    end_date = datetime.now()
    start_date = end_date - timedelta(days=timeframe_days)

    # Filter data based on the timeframe
    timeframe_data = df[(df['Timestamp'] >= start_date) & (df['Timestamp'] <= end_date)]

    # Generate multiple types of general alerts
    alerts = []

    # Soil moisture alert
    low_moisture_alert = timeframe_data[timeframe_data['Soil_Moisture_%'] < 30]
    if not low_moisture_alert.empty:
        alerts.append(f"Alert: Low soil moisture detected in multiple zones. Check irrigation systems.")

    # Temperature alert
    high_temp_alert = timeframe_data[timeframe_data['Temperature_C'] > 35]
    if not high_temp_alert.empty:
        alerts.append(f"Alert: High temperatures (>35°C) detected in multiple zones. Monitor crops for heat stress.")

    # Pest/Disease alert (based on status)
    pest_alert = timeframe_data[timeframe_data['Pest_Disease_Status'] != 'Healthy']
    if not pest_alert.empty:
        alerts.append(f"Alert: Pest or disease issues detected in several zones. Immediate action required.")

    return alerts


# Function to generate irrigation alerts based on specific conditions
def generate_irrigation_alerts():
    # Check for conditions like low soil moisture or water levels
    low_moisture_alerts = df[(df['Soil_Moisture_%'] < 30) | (df['Water_Level_mm'] < 50)]

    irrigation_alerts = []

    if not low_moisture_alerts.empty:
        # Group by zone and latitude to display alerts
        grouped_alerts = low_moisture_alerts.groupby(['Zone', 'Latitude']).size().reset_index(name='Count')

        for _, row in grouped_alerts.iterrows():
            zone, latitude, count = row['Zone'], row['Latitude'], row['Count']
            irrigation_alerts.append(
                f"Irrigation Alert: {count} instances of low moisture detected in Zone {zone}, Latitude {latitude:.2f}.")

    return irrigation_alerts


# Example usage:
crop_type = 'Maize'
result = estimate_yield_and_insights(crop_type)
if result[0] is not None:
    estimated_yield, correlation_insights, recommendations = result
    print(f"Crop Yield Estimate for {crop_type}: {estimated_yield:.2f} tons per hectare")
    print("Predictive Insights:", correlation_insights)
    print("Recommendations for optimizing yield:")
    for rec in recommendations:
        print(f"- {rec}")
else:
    print(result[1])

timeframe_alerts = generate_general_alerts(timeframe_days=1)
print("\nGeneral Alerts for last 1 day:")
for alert in timeframe_alerts:
    print(alert)

irrigation_alerts = generate_irrigation_alerts()
print("\nIrrigation Alerts:")
for alert in irrigation_alerts:
    print(alert)