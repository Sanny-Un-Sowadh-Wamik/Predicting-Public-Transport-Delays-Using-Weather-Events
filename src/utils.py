"""
Shared utilities for the Public Transport Delay Prediction project.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, 'public_transport_delays.csv')
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, 'outputs')
FIGURES_DIR = os.path.join(OUTPUTS_DIR, 'figures')
MODELS_DIR = os.path.join(OUTPUTS_DIR, 'models')
RESULTS_DIR = os.path.join(OUTPUTS_DIR, 'results')


def load_data(path=None):
    """Load and parse the public transport delays dataset."""
    if path is None:
        path = DATA_PATH
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    df['hour'] = pd.to_datetime(df['time'], format='%H:%M:%S').dt.hour
    return df


def add_derived_features(df):
    """Add derived columns used across multiple analyses."""
    df = df.copy()

    # Rush period
    conditions = [
        df['hour'].between(7, 9),
        df['hour'].between(17, 19),
    ]
    choices = ['Morning Rush', 'Evening Rush']
    df['rush_period'] = np.select(conditions, choices, default='Off-Peak')

    # Weekend flag
    df['is_weekend'] = df['weekday'].isin([5, 6]).astype(int)

    # Delay category bins
    bins = [-np.inf, 0, 5, 15, 30, np.inf]
    labels = ['No Delay', '1-5 min', '6-15 min', '16-30 min', '30+ min']
    df['delay_category'] = pd.cut(df['actual_arrival_delay_min'], bins=bins, labels=labels)

    # Adverse weather flag
    df['adverse_weather'] = df['weather_condition'].isin(['Rain', 'Snow', 'Storm', 'Fog']).astype(int)

    return df


def setup_plotting():
    """Configure matplotlib defaults for consistent visualizations."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'figure.figsize': (12, 6),
        'figure.dpi': 100,
        'savefig.dpi': 300,
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 16,
    })
    sns.set_palette('husl')


def save_figure(fig, name, subdir='figures'):
    """Save a matplotlib figure to outputs directory."""
    out_dir = os.path.join(OUTPUTS_DIR, subdir)
    os.makedirs(out_dir, exist_ok=True)
    filepath = os.path.join(out_dir, f'{name}.png')
    fig.savefig(filepath, bbox_inches='tight', dpi=300)
    print(f'Saved: {filepath}')
    return filepath
