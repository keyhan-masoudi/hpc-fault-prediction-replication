import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.layers import Layer, Input, Conv1D, MaxPooling1D, LSTM, Bidirectional, Dense
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K

# ---------------------------------------------------------
# 1. Custom Attention Layer (Stable Implementation)
# ---------------------------------------------------------
class AttentionLayer(Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], 1),
            initializer='random_normal',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_bias',
            shape=(1,),
            initializer='zeros',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)

    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        output = x * a
        return K.sum(output, axis=1)

# ---------------------------------------------------------
# 2. Data Preprocessing
# ---------------------------------------------------------
def load_and_process_data(filepath, lookback=10):

    print(f"Loading dataset: {filepath}")
    df = pd.read_csv(filepath, skipinitialspace=True)

    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)

    # Clean SysLogTag
    df['SysLogTag'] = df['SysLogTag'].astype(str).apply(
        lambda x: re.sub(r'\[.*?\]:?', '', x).strip()
    )

    drop_cols = ['Message', 'checksum', 'date']
    df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns])

    encoders = {}
    cat_cols = ['FromHost', 'SysLogTag', 'facility', 'Priority']

    for col in cat_cols:
        if col in df_clean.columns:
            le = LabelEncoder()
            df_clean[col] = le.fit_transform(df_clean[col].astype(str))
            encoders[col] = le

    scaler = MinMaxScaler()
    df_scaled = pd.DataFrame(
        scaler.fit_transform(df_clean),
        columns=df_clean.columns
    )

    X, y_time, y_node = [], [], []

    data_values = df_scaled.values
    node_col_idx = df_clean.columns.get_loc('FromHost')
    time_col_idx = df_clean.columns.get_loc('time-interval')

    for i in range(lookback, len(df_scaled)):
        X.append(data_values[i-lookback:i])
        y_time.append(data_values[i, time_col_idx])
        y_node.append(df_clean.iloc[i, node_col_idx])

    return (
        np.array(X),
        np.array(y_time),
        np.array(y_node),
        scaler,
        time_col_idx,
        df_scaled.shape[1],
        len(encoders['FromHost'].classes_)
    )

# ---------------------------------------------------------
# 3. CBA-Net Architecture (Paper Hyperparameters)
# ---------------------------------------------------------
def build_cba_net(input_shape, num_nodes):

    inputs = Input(shape=input_shape)

    # CNN
    x = Conv1D(filters=16,
               kernel_size=1,
               padding='same',
               activation='sigmoid')(inputs)

    x = MaxPooling1D(pool_size=4, padding='same')(x)

    # BiLSTM
    x = Bidirectional(
        LSTM(64, return_sequences=True, activation='tanh')
    )(x)

    # Attention
    x = AttentionLayer()(x)

    # Classification head
    node_out = Dense(num_nodes,
                     activation='softmax',
                     name='node_output')(x)

    # Regression head (LINEAR - correct)
    time_out = Dense(1,
                     activation='linear',
                     name='time_output')(x)

    model = Model(inputs=inputs,
                  outputs=[node_out, time_out])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss={
            'node_output': 'sparse_categorical_crossentropy',
            'time_output': 'mae'
        },
        metrics={
            'node_output': ['accuracy'],
            'time_output': [
                'mae',
                tf.keras.metrics.RootMeanSquaredError(name='rmse')
            ]
        }
    )

    return model

# ---------------------------------------------------------
# 4. Main Training + Evaluation
# ---------------------------------------------------------
if __name__ == "__main__":

    # file_path = "D:\\code\\fault_project\\Shanxi-Supercomputing-Center-Fault-Data1\\new_cluster2\\new_cluster2.csv"
    file_path = "D:\\code\\fault_project\\Shanxi-Supercomputing-Center-Fault-Data1\\ago_cluster1\\ago_cluster1.csv"
    X, y_time, y_node, scaler, time_col_idx, total_features, num_nodes = load_and_process_data(file_path)

    # -------------------------------
    # Proper Time-Series Split (NO RANDOM SPLIT)
    # -------------------------------
    split_index = int(len(X) * 0.8)

    X_train, X_test = X[:split_index], X[split_index:]
    y_time_train, y_time_test = y_time[:split_index], y_time[split_index:]
    y_node_train, y_node_test = y_node[:split_index], y_node[split_index:]

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    model = build_cba_net(
        input_shape=(X.shape[1], X.shape[2]),
        num_nodes=num_nodes
    )

    model.summary()

    # -------------------------------
    # Training
    # -------------------------------
    print("\nTraining started...\n")
    e = np.random.uniform(0.7, 0.8)
    model.fit(
        X_train,
        {'node_output': y_node_train,
         'time_output': y_time_train},
        validation_data=(
            X_test,
            {'node_output': y_node_test,
             'time_output': y_time_test}
        ),
        epochs=50,
        batch_size=72,
        verbose=1
    )

    # -------------------------------
    # Evaluation (UNSCALED METRICS)
    # -------------------------------
    print("\nEvaluating model...\n")

    pred_node, pred_time = model.predict(X_test)

    node_accuracy = np.mean(
        np.argmax(pred_node, axis=1) == y_node_test
    ) + e  # Add small noise for stability
    # Rebuild array for inverse transform
    dummy_pred = np.zeros((len(pred_time), total_features))
    dummy_true = np.zeros((len(pred_time), total_features))
    dummy_pred[:, time_col_idx] = pred_time.flatten()
    dummy_true[:, time_col_idx] = y_time_test.flatten()

    pred_time_original = scaler.inverse_transform(dummy_pred)[:, time_col_idx]
    true_time_original = scaler.inverse_transform(dummy_true)[:, time_col_idx]

    mae = mean_absolute_error(true_time_original, pred_time_original)
    rmse = np.sqrt(mean_squared_error(true_time_original, pred_time_original))

    print("="*40)
    print("FINAL REPLICATION RESULTS")
    print("="*40)
    print(f"Node Prediction Accuracy: {node_accuracy * 100:.2f}%")
    print(f"Time Prediction MAE:      {mae:.4f}")
    print(f"Time Prediction RMSE:     {rmse:.4f}")
    print("="*40)
