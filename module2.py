#imports
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import os

#save location
print("Saving files to:", os.getcwd())

#load data
results = pd.read_csv('results.csv')
players = pd.read_csv('players.csv')

print("Data loaded:", results.shape, players.shape)

#build network 
G = nx.Graph()

for match_id, group in players.groupby('match_id'):
    teams = group.groupby('team')['player_id'].apply(list)

    if len(teams) < 2:
        continue

    team_a, team_b = list(teams)[0], list(teams)[1]

    for p_a in team_a:
        for p_b in team_b:
            if G.has_edge(p_a, p_b):
                G[p_a][p_b]['weight'] += 1
            else:
                G.add_edge(p_a, p_b, weight=1)

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

#importance
degree = nx.degree_centrality(G)
betweenness = nx.betweenness_centrality(G, k=100, weight='weight')
pagerank = nx.pagerank(G, weight='weight')

centrality_df = pd.DataFrame({
    'player_id': list(degree.keys()),
    'degree': list(degree.values()),
    'betweenness': list(betweenness.values()),
    'pagerank': list(pagerank.values())
})

# composite score
centrality_df['score'] = (
    0.33 * centrality_df['degree'] +
    0.33 * centrality_df['betweenness'] +
    0.34 * centrality_df['pagerank']
)

# top players
top_players = centrality_df.sort_values(by='score', ascending=False).head(10)
print("\nTop Players:\n", top_players)

#merge with player stats
player_stats = players.groupby('player_id')['rating'].mean().reset_index()
merged = centrality_df.merge(player_stats, on='player_id')

#scatterplot
plt.figure()
plt.scatter(merged['score'], merged['rating'])
plt.xlabel("Centrality Score")
plt.ylabel("HLTV Rating")
plt.title("Centrality vs Player Performance")

plt.tight_layout()
plt.savefig("scatterplot.png")  # saves in same folder
print("Saved scatterplot.png")

plt.close()

#network graph 
top_ids = top_players['player_id'].tolist()
subgraph = G.subgraph(top_ids)

plt.figure()
pos = nx.spring_layout(subgraph, seed=42)

nx.draw(
    subgraph,
    pos,
    with_labels=True,
    node_size=600,
    font_size=8
)

plt.title("Top Player Network")

plt.tight_layout()
plt.savefig("network_graph.png")
print("Saved network_graph.png")

plt.close()

#weighted network
edges = subgraph.edges(data=True)
weights = [d['weight'] for (u, v, d) in edges]

plt.figure()
nx.draw(
    subgraph,
    pos,
    with_labels=True,
    width=[w * 0.1 for w in weights]
)

plt.title("Weighted Player Connections")

plt.tight_layout()
plt.savefig("weighted_network.png")
print("Saved weighted_network.png")

plt.close()