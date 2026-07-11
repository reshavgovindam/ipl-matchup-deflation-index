# ============================================
# IPL MATCHUP DEFLATION ANALYSIS
# Pure Python loader - handles mixed format
# ============================================

import pandas as pd
import numpy as np
import glob

# ---- STEP 1: Find all CSV files ----
all_files = glob.glob("*.csv")
print(f"Total CSV files found: {len(all_files)}")

# ---- STEP 2: Read every file line by line ----
# We skip info rows and keep only ball rows

ball_rows = []

for f in all_files:
    try:
        with open(f, "r", encoding="utf-8") as file:
            for line in file:
                # Only keep lines that start with 'ball,'
                if line.startswith("ball,"):
                    # Remove newline, split by comma
                    parts = line.strip().split(",")
                    # Pad to 21 columns if shorter
                    while len(parts) < 21:
                        parts.append("")
                    # Keep first 21 columns + filename
                    ball_rows.append(parts[:21] + [f])
    except:
        pass

print(f"Total ball rows collected: {len(ball_rows)}")

# ---- STEP 3: Convert to DataFrame ----
df_raw = pd.DataFrame(ball_rows, columns=[
    'type', 'innings', 'over', 'batting_team',
    'striker', 'non_striker', 'bowler',
    'runs_off_bat', 'extras',
    'wides', 'noballs', 'byes', 'legbyes', 'penalty',
    'wicket_type', 'player_dismissed',
    'col17', 'col18', 'col19', 'col20', 'col21', 'file'
])

print(f"\nDataFrame shape: {df_raw.shape}")

# ---- STEP 4: Fix data types ----
df_raw['runs_off_bat'] = pd.to_numeric(
    df_raw['runs_off_bat'], errors='coerce'
).fillna(0)

df_raw['wides'] = pd.to_numeric(
    df_raw['wides'], errors='coerce'
)

# ---- STEP 5: Remove wide balls ----
df = df_raw[df_raw['wides'].isna()].copy()
print(f"After removing wides: {len(df)} rows")

# ---- STEP 6: Create wicket column ----
df['wicket'] = df['wicket_type'].apply(
    lambda x: 0 if (pd.isna(x) or str(x).strip() == '') else 1
)

# ---- STEP 7: Define bowling types ----
bowling_types = {
    'JJ Bumrah': 'Right-arm pace',
    'Mohammed Shami': 'Right-arm pace',
    'B Kumar': 'Right-arm pace',
    'K Rabada': 'Right-arm pace',
    'A Nortje': 'Right-arm pace',
    'DJ Bravo': 'Right-arm pace',
    'SL Malinga': 'Right-arm pace',
    'DL Chahar': 'Right-arm pace',
    'RD Chahar': 'Right-arm pace',
    'M Pathirana': 'Right-arm pace',
    'Sandeep Sharma': 'Right-arm pace',
    'UT Yadav': 'Right-arm pace',
    'KA Pollard': 'Right-arm pace',
    'LH Ferguson': 'Right-arm pace',
    'PP Chawla': 'Right-arm pace',
    'Arshdeep Singh': 'Left-arm pace',
    'TA Boult': 'Left-arm pace',
    'T Natarajan': 'Left-arm pace',
    'Shaheen Afridi': 'Left-arm pace',
    'HV Patel': 'Left-arm pace',
    'Yash Dayal': 'Left-arm pace',
    'R Ashwin': 'Off-spin',
    'Harbhajan Singh': 'Off-spin',
    'SP Narine': 'Off-spin',
    'Washington Sundar': 'Off-spin',
    'K Gowtham': 'Off-spin',
    'Axar Patel': 'Left-arm spin',
    'Kuldeep Yadav': 'Left-arm wrist spin',
    'YS Chahal': 'Leg-spin',
    'Rashid Khan': 'Leg-spin',
    'A Mishra': 'Leg-spin',
    'Imran Tahir': 'Leg-spin',
    'R Tewatia': 'Leg-spin',
}

df['bowling_type'] = df['bowler'].map(bowling_types)

# ---- STEP 8: Filter for target players ----
target_players = [
    'RG Sharma', 'V Kohli', 'KL Rahul',
    'HH Pandya', 'SV Samson', 'SA Yadav',
    'JC Buttler', 'DA Warner', 'F du Plessis',
    'GJ Maxwell', 'AD Russell', 'IS Kishan',
    'YBK Jaiswal', 'H Klaasen', 'RR Pant'
]

df_players = df[df['striker'].isin(target_players)].copy()
df_players = df_players[df_players['bowling_type'].notna()].copy()

print(f"\nBalls for target players: {len(df_players)}")

print("\nPlayers found:")
print(df_players['striker'].value_counts())

print("\nBowling types distribution:")
print(df_players['bowling_type'].value_counts())

print("\nSample data:")
print(df_players[[
    'striker', 'bowler', 'bowling_type',
    'runs_off_bat', 'wicket'
]].head(10))



# ============================================
# STEP 4: CALCULATE MATCHUP DEFLATION INDEX
# ============================================

# ---- 4A: Calculate each player's OVERALL stats ----
# For every player, calculate their average performance
# across ALL bowling types combined

overall_stats = df_players.groupby('striker').agg(
    total_balls   = ('runs_off_bat', 'count'),
    total_runs    = ('runs_off_bat', 'sum'),
    total_wickets = ('wicket', 'sum')
).reset_index()

# Strike Rate = (runs scored / balls faced) x 100
overall_stats['overall_SR'] = (
    overall_stats['total_runs'] /
    overall_stats['total_balls'] * 100
).round(1)

# Boundary % = balls where 4 or 6 was scored / total balls x 100
boundary_balls = df_players[
    df_players['runs_off_bat'].isin([4, 6])
].groupby('striker').size().reset_index(name='boundary_balls')

overall_stats = overall_stats.merge(boundary_balls, on='striker', how='left')
overall_stats['boundary_balls'] = overall_stats['boundary_balls'].fillna(0)
overall_stats['overall_BD'] = (
    overall_stats['boundary_balls'] /
    overall_stats['total_balls'] * 100
).round(1)

print("=== OVERALL PLAYER STATS ===")
print(overall_stats[[
    'striker', 'total_balls', 'overall_SR', 'overall_BD'
]].to_string(index=False))

# ---- 4B: Calculate stats by BOWLING TYPE ----
# For every player + bowling type combination,
# calculate their performance

matchup_stats = df_players.groupby(
    ['striker', 'bowling_type']
).agg(
    balls         = ('runs_off_bat', 'count'),
    runs          = ('runs_off_bat', 'sum'),
    wickets       = ('wicket', 'sum')
).reset_index()

# Strike rate per matchup
matchup_stats['matchup_SR'] = (
    matchup_stats['runs'] /
    matchup_stats['balls'] * 100
).round(1)

# Boundary % per matchup
boundary_matchup = df_players[
    df_players['runs_off_bat'].isin([4, 6])
].groupby(['striker', 'bowling_type']).size().reset_index(
    name='boundary_balls'
)

matchup_stats = matchup_stats.merge(
    boundary_matchup,
    on=['striker', 'bowling_type'],
    how='left'
)
matchup_stats['boundary_balls'] = matchup_stats['boundary_balls'].fillna(0)
matchup_stats['matchup_BD'] = (
    matchup_stats['boundary_balls'] /
    matchup_stats['balls'] * 100
).round(1)

print("\n=== MATCHUP STATS (first 20 rows) ===")
print(matchup_stats[[
    'striker', 'bowling_type', 'balls',
    'matchup_SR', 'matchup_BD'
]].head(20).to_string(index=False))

# ---- 4C: Merge overall stats with matchup stats ----
# This puts overall SR and matchup SR side by side
# so we can calculate the DROP

analysis = matchup_stats.merge(
    overall_stats[['striker', 'overall_SR', 'overall_BD']],
    on='striker',
    how='left'
)

# ---- 4D: Calculate the DROP ----
# How much does SR fall in this specific matchup?
analysis['SR_drop'] = (
    analysis['matchup_SR'] - analysis['overall_SR']
).round(1)

analysis['BD_drop'] = (
    analysis['matchup_BD'] - analysis['overall_BD']
).round(1)

# SR drop as a percentage of overall SR
# e.g. if overall SR is 140 and matchup SR is 84
# that's a 40% drop — very significant
analysis['SR_drop_pct'] = (
    analysis['SR_drop'] / analysis['overall_SR'] * 100
).round(1)

print("\n=== SR DROP BY MATCHUP ===")
print(analysis[[
    'striker', 'bowling_type', 'overall_SR',
    'matchup_SR', 'SR_drop', 'SR_drop_pct'
]].sort_values('SR_drop').head(20).to_string(index=False))

# ---- 4E: Find each player's KRYPTONITE ----
# The bowling type where their SR drops the most

kryptonite = analysis.loc[
    analysis.groupby('striker')['SR_drop'].idxmin()
][['striker', 'bowling_type', 'SR_drop', 'SR_drop_pct']].copy()

kryptonite.columns = [
    'striker', 'kryptonite_type',
    'kryptonite_SR_drop', 'kryptonite_SR_drop_pct'
]

print("\n=== EACH PLAYER'S KRYPTONITE ===")
print(kryptonite.sort_values(
    'kryptonite_SR_drop'
).to_string(index=False))

# ---- 4F: Calculate the MATCHUP DEFLATION INDEX ----
# MDI Formula:
# We combine three factors:
# 1. How much SR drops (weight: 50%)
# 2. How much boundary % drops (weight: 30%)
# 3. How consistent the drop is (weight: 20%)
#
# Then scale to 0-100

# Get worst matchup per player
worst_SR = analysis.groupby('striker')['SR_drop'].min().reset_index()
worst_SR.columns = ['striker', 'worst_SR_drop']

worst_BD = analysis.groupby('striker')['BD_drop'].min().reset_index()
worst_BD.columns = ['striker', 'worst_BD_drop']

# Spread = difference between best and worst matchup SR
# High spread = very inconsistent = higher risk
spread = analysis.groupby('striker')['matchup_SR'].apply(
    lambda x: x.max() - x.min()
).reset_index()
spread.columns = ['striker', 'SR_spread']

# Combine into MDI table
mdi = overall_stats[['striker', 'overall_SR']].copy()
mdi = mdi.merge(worst_SR, on='striker')
mdi = mdi.merge(worst_BD, on='striker')
mdi = mdi.merge(spread, on='striker')
mdi = mdi.merge(
    kryptonite[['striker', 'kryptonite_type']],
    on='striker'
)

# Normalize each component to 0-100 scale
def normalize(series):
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series([50] * len(series))
    return ((series - mn) / (mx - mn) * 100).round(1)

# For drops: more negative = worse = higher MDI
mdi['SR_component']     = normalize(-mdi['worst_SR_drop'])
mdi['BD_component']     = normalize(-mdi['worst_BD_drop'])
mdi['spread_component'] = normalize(mdi['SR_spread'])

# Weighted MDI score
mdi['MDI'] = (
    mdi['SR_component']     * 0.50 +
    mdi['BD_component']     * 0.30 +
    mdi['spread_component'] * 0.20
).round(1)

# Risk category
def risk_category(mdi_score):
    if mdi_score >= 60:
        return 'HIGH RISK'
    elif mdi_score >= 35:
        return 'MEDIUM RISK'
    else:
        return 'LOW RISK'

mdi['risk'] = mdi['MDI'].apply(risk_category)

print("\n=== MATCHUP DEFLATION INDEX — FINAL RESULTS ===")
print(mdi[[
    'striker', 'overall_SR', 'worst_SR_drop',
    'MDI', 'risk', 'kryptonite_type'
]].sort_values('MDI', ascending=False).to_string(index=False))


# ============================================
# STEP 5: VISUALIZATIONS
# ============================================

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set visual style
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.facecolor'] = '#0f1117'
plt.rcParams['axes.facecolor'] = '#1a1d2e'
plt.rcParams['text.color'] = 'white'
plt.rcParams['axes.labelcolor'] = 'white'
plt.rcParams['xtick.color'] = 'white'
plt.rcParams['ytick.color'] = 'white'

# Color mapping for risk
risk_colors = {
    'HIGH RISK':   '#E24B4A',
    'MEDIUM RISK': '#EF9F27',
    'LOW RISK':    '#639922'
}

# ============================================
# CHART 1: MDI Bar Chart — Risk Rankings
# ============================================

fig, ax = plt.subplots(figsize=(14, 7))
fig.patch.set_facecolor('#0f1117')
ax.set_facecolor('#1a1d2e')

# Sort by MDI descending
mdi_sorted = mdi.sort_values('MDI', ascending=True)

colors = [risk_colors[r] for r in mdi_sorted['risk']]

bars = ax.barh(
    mdi_sorted['striker'],
    mdi_sorted['MDI'],
    color=colors,
    edgecolor='none',
    height=0.6
)

# Add MDI value labels on bars
for bar, val in zip(bars, mdi_sorted['MDI']):
    ax.text(
        bar.get_width() + 1,
        bar.get_y() + bar.get_height()/2,
        f'{val}',
        va='center', ha='left',
        color='white', fontsize=10, fontweight='bold'
    )

# Add kryptonite label inside bar
for bar, ktype, striker in zip(
    bars,
    mdi_sorted['kryptonite_type'],
    mdi_sorted['striker']
):
    if bar.get_width() > 15:
        ax.text(
            1,
            bar.get_y() + bar.get_height()/2,
            f'Kryptonite: {ktype}',
            va='center', ha='left',
            color='white', fontsize=8, alpha=0.85
        )

ax.set_xlabel('Matchup Deflation Index (MDI)', fontsize=12, color='white')
ax.set_title(
    'IPL Auction Risk Assessment — Matchup Deflation Index\n'
    'Higher score = easier to neutralize tactically',
    fontsize=14, color='white', fontweight='bold', pad=15
)

# Legend
patches = [
    mpatches.Patch(color='#E24B4A', label='High Risk (MDI ≥ 60)'),
    mpatches.Patch(color='#EF9F27', label='Medium Risk (MDI 35–60)'),
    mpatches.Patch(color='#639922', label='Low Risk / Robust (MDI < 35)'),
]
ax.legend(handles=patches, loc='lower right',
          facecolor='#1a1d2e', labelcolor='white', fontsize=9)

ax.set_xlim(0, 115)
ax.spines[['top','right','bottom','left']].set_visible(False)
plt.tight_layout()
plt.savefig('chart1_mdi_rankings.png', dpi=150,
            bbox_inches='tight', facecolor='#0f1117')
plt.show()
print("Chart 1 saved!")

# ============================================
# CHART 2: Heatmap — SR by Player vs Bowling Type
# ============================================

# Pivot table: players as rows, bowling types as columns
pivot_SR = analysis.pivot_table(
    values='matchup_SR',
    index='striker',
    columns='bowling_type',
    aggfunc='mean'
).round(1)

fig, ax = plt.subplots(figsize=(13, 8))
fig.patch.set_facecolor('#0f1117')

sns.heatmap(
    pivot_SR,
    annot=True,
    fmt='.0f',
    cmap='RdYlGn',
    linewidths=0.5,
    linecolor='#0f1117',
    ax=ax,
    cbar_kws={'label': 'Strike Rate'},
    annot_kws={'size': 10, 'weight': 'bold'}
)

ax.set_title(
    'Strike Rate Heatmap — Every Player vs Every Bowling Type\n'
    'Red = danger zone | Green = comfortable zone',
    fontsize=13, color='white', fontweight='bold', pad=15
)
ax.set_xlabel('Bowling Type', fontsize=11, color='white')
ax.set_ylabel('Batsman', fontsize=11, color='white')
ax.tick_params(colors='white')
plt.xticks(rotation=30, ha='right', color='white')
plt.yticks(rotation=0, color='white')
plt.tight_layout()
plt.savefig('chart2_sr_heatmap.png', dpi=150,
            bbox_inches='tight', facecolor='#0f1117')
plt.show()
print("Chart 2 saved!")

# ============================================
# CHART 3: Scatter — Overall SR vs MDI
# (Value for Money analysis)
# ============================================

# Auction prices dictionary
auction_prices = {
    'RG Sharma': 16, 'V Kohli': 21, 'KL Rahul': 18,
    'HH Pandya': 15, 'SV Samson': 14, 'SA Yadav': 20,
    'JC Buttler': 15, 'DA Warner': 13.5, 'F du Plessis': 7,
    'GJ Maxwell': 11, 'AD Russell': 12, 'IS Kishan': 15.25,
    'YBK Jaiswal': 18, 'H Klaasen': 23, 'RR Pant': 27
}

mdi['price'] = mdi['striker'].map(auction_prices)

fig, ax = plt.subplots(figsize=(13, 8))
fig.patch.set_facecolor('#0f1117')
ax.set_facecolor('#1a1d2e')

for _, row in mdi.iterrows():
    color = risk_colors[row['risk']]
    size  = (row['price'] or 10) * 25

    ax.scatter(
        row['MDI'],
        row['overall_SR'],
        s=size,
        color=color,
        alpha=0.85,
        edgecolors='white',
        linewidth=0.8,
        zorder=3
    )

    ax.annotate(
        row['striker'],
        (row['MDI'], row['overall_SR']),
        textcoords="offset points",
        xytext=(8, 4),
        fontsize=8.5,
        color='white'
    )

# Quadrant lines
ax.axvline(x=35, color='#EF9F27', linestyle='--',
           alpha=0.5, linewidth=1)
ax.axvline(x=60, color='#E24B4A', linestyle='--',
           alpha=0.5, linewidth=1)

# Quadrant labels
ax.text(5,  175, '✅ IDEAL BUY\nHigh SR + Low Risk',
        color='#639922', fontsize=9, alpha=0.8)
ax.text(65, 175, '⚠️ AVOID\nHigh SR but High Risk',
        color='#E24B4A', fontsize=9, alpha=0.8)
ax.text(65, 105, '❌ WORST BUY\nLow SR + High Risk',
        color='#E24B4A', fontsize=9, alpha=0.8)

ax.set_xlabel('Matchup Deflation Index →  (Higher = More Risky)',
              fontsize=11, color='white')
ax.set_ylabel('Overall Strike Rate →  (Higher = Better)',
              fontsize=11, color='white')
ax.set_title(
    'Auction Value Matrix — Strike Rate vs Tactical Risk\n'
    'Bubble size = Auction price (₹ Crore)',
    fontsize=13, color='white', fontweight='bold', pad=15
)

patches = [
    mpatches.Patch(color='#E24B4A', label='High Risk'),
    mpatches.Patch(color='#EF9F27', label='Medium Risk'),
    mpatches.Patch(color='#639922', label='Low Risk'),
]
ax.legend(handles=patches, facecolor='#1a1d2e',
          labelcolor='white', fontsize=9)
ax.spines[['top','right']].set_visible(False)
ax.spines[['bottom','left']].set_color('#444')
plt.tight_layout()
plt.savefig('chart3_auction_matrix.png', dpi=150,
            bbox_inches='tight', facecolor='#0f1117')
plt.show()
print("Chart 3 saved!")

# ============================================
# CHART 4: Individual player deep dive
# SR drop by bowling type — Top 6 players
# ============================================

top6 = mdi.sort_values('MDI', ascending=False).head(6)['striker'].tolist()
analysis_top6 = analysis[analysis['striker'].isin(top6)]

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.patch.set_facecolor('#0f1117')
fig.suptitle(
    'Individual Matchup Breakdown — Top 6 Risk Players\n'
    'Orange line = overall SR average',
    fontsize=13, color='white', fontweight='bold', y=1.01
)

axes = axes.flatten()

for i, player in enumerate(top6):
    ax = axes[i]
    ax.set_facecolor('#1a1d2e')

    pdata = analysis_top6[
        analysis_top6['striker'] == player
    ].sort_values('matchup_SR')

    bar_colors = [
        '#E24B4A' if v == pdata['matchup_SR'].min()
        else '#639922' if v >= pdata['overall_SR'].iloc[0]
        else '#EF9F27'
        for v in pdata['matchup_SR']
    ]

    ax.bar(
        range(len(pdata)),
        pdata['matchup_SR'],
        color=bar_colors,
        edgecolor='none'
    )

    # Overall SR line
    ax.axhline(
        y=pdata['overall_SR'].iloc[0],
        color='#EF9F27',
        linestyle='--',
        linewidth=1.5,
        label=f"Avg SR: {pdata['overall_SR'].iloc[0]}"
    )

    ax.set_xticks(range(len(pdata)))
    ax.set_xticklabels(
        pdata['bowling_type'],
        rotation=25, ha='right',
        fontsize=7.5, color='white'
    )
    ax.set_title(
        f"{player}  |  MDI: {mdi[mdi['striker']==player]['MDI'].values[0]}",
        color='white', fontsize=10, fontweight='bold'
    )
    ax.set_ylabel('Strike Rate', fontsize=8, color='white')
    ax.tick_params(colors='white')
    ax.spines[['top','right','bottom','left']].set_visible(False)
    ax.legend(fontsize=7, facecolor='#1a1d2e', labelcolor='white')

plt.tight_layout()
plt.savefig('chart4_player_breakdown.png', dpi=150,
            bbox_inches='tight', facecolor='#0f1117')
plt.show()
print("Chart 4 saved!")

print("\n✅ ALL 4 CHARTS SAVED SUCCESSFULLY!")
print("Files created:")
print("  → chart1_mdi_rankings.png")
print("  → chart2_sr_heatmap.png")
print("  → chart3_auction_matrix.png")
print("  → chart4_player_breakdown.png")