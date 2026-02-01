import numpy as np
import json
import torch
from pathlib import Path

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees)
    """
    # convert decimal degrees to radians 
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    # haversine formula 
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a)) 
    r = 6371 # Radius of earth in kilometers. Use 3956 for miles
    return c * r

def build_adjacency_matrix(metadata_path, sigma=10.0):
    """
    Builds an adjacency matrix based on spatial distance.
    Wind-advection correlation is planned for multi-site dynamics.
    """
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    node_ids = sorted(metadata.keys())
    num_nodes = len(node_ids)
    adj = np.zeros((num_nodes, num_nodes))
    
    coords = []
    for nid in node_ids:
        coords.append((metadata[nid]['latitude'], metadata[nid]['longitude']))
    
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i == j:
                adj[i, j] = 1.0
            else:
                dist = haversine_distance(coords[i][0], coords[i][1], coords[j][0], coords[j][1])
                # Gaussian kernel
                adj[i, j] = np.exp(-dist**2 / sigma**2)
                
    # Normalize adjacency matrix
    # Standard GCN normalization: D^-1/2 * A * D^-1/2
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = np.diag(d_inv_sqrt)
    adj_normalized = d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt)
    
    return adj_normalized, node_ids

def main():
    base_dir = Path(r"c:\Users\hvs22\OneDrive\Desktop\Solar forecasting")
    meta_path = base_dir / "data" / "cleaned" / "master_metadata.json"
    output_dir = base_dir / "data" / "graph"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not meta_path.exists():
        print("Metadata not found. Run data_prep.py first.")
        return
        
    adj, node_ids = build_adjacency_matrix(meta_path)
    
    # Save as numpy array
    np.save(output_dir / "adj_matrix.npy", adj)
    with open(output_dir / "node_ids.json", 'w') as f:
        json.dump(node_ids, f)
        
    print(f"Adjacency matrix built for {len(node_ids)} nodes.")
    print(f"Saved to {output_dir}")

if __name__ == "__main__":
    main()
