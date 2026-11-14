import glob
import open3d as o3d, numpy as np
import argparse
import random

#Parser definiton (allows script to be run like the command)
parser = argparse.ArgumentParser(description='''Point Cloud Visualizer
Displays point cloud with the colour repesenting normals'''
,formatter_class=argparse.RawDescriptionHelpFormatter)

#Parameters for the command
parser.add_argument('-p','--path', help="Path to the point cloud we want show, if not set we pick from the random folder")
parser.add_argument('-r','--random_choice_folder',
                    help="Directory from which we pick a random point clous if -p is not set (default is data/ShapeNet)"
                    ,default="data/ShapeNet")

#parses
args = parser.parse_args()

#decideces wheter to pick random or not
if args.path:
    path =args.path
else:
    path= random.choice(glob.glob(f"{args.random_choice_folder}/**/*.npz", recursive=True))
    print(f"No path provided, using: {path}")

#loads data
data = np.load(path, allow_pickle=False)

#takes normals and points
pts = data["points"].astype(np.float32)
nrm = data["normals"].astype(np.float32)

#makes pts into a o3d poincloud
pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))

#maps colour from -1 -> 1 to 0 -> 1, since its a 3D vector it converts to colour nicely
pcd.colors = o3d.utility.Vector3dVector((nrm.astype(np.float64) + 1) / 2) 

#draw to screen
o3d.visualization.draw([pcd])
