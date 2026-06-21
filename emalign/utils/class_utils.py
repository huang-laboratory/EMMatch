import math
import numpy as np

from collections import namedtuple


MRCObject = namedtuple("MRCObject", ["grid", "voxel_size", "nxyzstart", "origin"])


class Chain:
    def __init__(self, chain_id):
        self.chain_id = chain_id  # chain id name

        self.n_atoms = 0  # number of atoms in the chain
        self.n_residues = 0  # number of residues in the chain

        self.coords = None  # (3, m_atoms), atom coordinates
        self.centroid = np.array([0.0, 0.0, 0.0])  # (3,), centroid of the chain
        
        self.residue_numbers = []  # (n_atoms,), residue numbers for each atom
        self.scores = None  # (n_atoms,), scores for each atom
        self.weights = []  # (n_atoms,), weights for each atom

        self.n_segments = 0  # Number of segments (domains) in the chain
        self.segment_numbers = []  # (n_atoms,), segment index for each main-chain atom
        self.n_frags = 0  # Number of fragments (based on SS/segment changes)
        self.frag_numbers = []  # (n_atoms,), fragment index for each main-chain atom
        
        self.n_solutions = 0  # Number of solutions for the chain
        self.solutions = None  # (8, n_segments, n_solutions), 3D array for solution data
        self.solution = None  # (8, n_solutions) OR (8, n_segments), 2D array for simplified solution data
        
        self.adj_mat = None  # (n_segments, n_segments), adjacency matrix for segments
        
        self.std = 0.0  # Standard deviation of scores/coordinates
        self.mean = 0.0  # Mean value of scores/coordinates
        
        self.is_assigned = False  # Whether the chain has been assigned a solution/state
        self.is_ill = False  # Whether the chain has invalid segment/domain data
        
        self.use_sym = False  # Whether symmetry is used for this chain
        self.n_syms = 0  # Number of symmetry operations
        self.sym_mats = None  # (3D array for symmetry matrices, dimension not specified in Fortran but aligns with allocatable sym_mats(:, :, :))
        
        self.sec_strs = []  # (n_atoms,), secondary structure type for each atom: 1=helix,2=sheet,3=coil


    def calculate_centroid(self):
        if self.coords is not None and self.n_atoms > 0:
            min_vals = np.min(self.coords, axis=1)
            max_vals = np.max(self.coords, axis=1)
            self.centroid = (min_vals + max_vals) / 2.0


class MRC:
    def __init__(self):
        self.data = np.array([], dtype=np.float64)  # (x,y,z)
        self.vsize = [1.0, 1.0, 1.0]  # (x,y,z)
        self.nxyzstart = [0, 0, 0]  # (x,y,z)


class Points:
    def __init__(self):
        self.cd = np.array([], dtype=np.float64)  # (Ncd, 3), coordinate after drift
        self.dens = np.array([], dtype=np.float64)  # (Ncd,), density (weight sum)
        self.member = np.array([], dtype=np.int32)  # (Ncd,), cluster membership
        self.coords = np.array([], dtype=np.float64)  # (Nmerge, 3), final cluster center (physical coordinate)
        self.densities = np.array([], dtype=np.float64)  # (Nmerge,), final cluster density
        self.dmax = 0.0  # maximum density
        self.dmin = 0.0  # minimum density


class ChainData:
    def __init__(self):
        self.id = None  # chain id name

        self.n_domain = 0  # number of domains in the chain
        self.domain_ids = None  # (N,), domain ids for each atom
        self.n_solution = 0  # number of effective pose
        self.solutions = None  # (8, n_domain, n_solutions)
        self.is_assigned = None  # (n_domain, n_solutions), whether each solution is assigned to a domain
        self.centroids = None  # (n_domain, 3), domain centroids
        self.is_ill = False

        self.n_residue = 0  # number of residues in the chain
        self.n_frags = 0  # number of fragments in the chain
        self.frag_ids = None  # (N,), fragment ids for each atom

        self.n_atom = 0  # number of atoms in the chain
        self.coords = None  # (N, 3), atom coordinates
        self.weights = None  # (N,), atom weights (e.g., density)


class GraphModel:
    def __init__(self, n_vertex):
        self.n_vertex = n_vertex  # number of vertices (candidate poses for all links) in the graph
        self.adjacency_matrix = np.ones((n_vertex, n_vertex), dtype=np.int32)  # (n_vertex, n_vertex), adjacency matrix
        self.vertex_scores = np.zeros((n_vertex,), dtype=np.float64)  # (n_vertex,), vertex scores(match & clash score)
        self.clash_matrix = np.zeros((n_vertex, n_vertex), dtype=np.float64)  # (n_vertex, n_vertex), clash matrix
        self.chain_ids = np.zeros((n_vertex,), dtype=np.int32)  # (n_vertex,), chain ids for each vertex
        self.solution_ids = np.zeros((n_vertex,), dtype=np.int32)  # (n_vertex,), solution ids for each vertex


class Params:
    # constants
    PI = math.pi

    # common parameters
    resolution = 5.0
    resolution1 = 5.0
    resolution2 = 5.0

    ### FTMatch parameters
    # FFT alignment parameters
    fgrid = 3.0
    angle_step = 15.0
    n_trans = 8
    fft_batch_size = 8
    fft_topk_mode = "per_rotation"
    resolution_sigma_scale = 1.5
    # simplex refinemant parameters
    sgrid = 1.5
    simplex_topn = 0
    # simplex result
    mean = 0.0
    std = 0.0
    means = np.array([], dtype=np.float32)  # (ns,), mean score for each domain
    stds = np.array([], dtype=np.float32)  # (ns,), std score for each domain
    slowera = np.array([], dtype=np.float32)  # (3,) lower bound of structure A while simplex
    suppera = np.array([], dtype=np.float32)  # (3,) upper bound of structure A while simplex
    nxyz0 = np.array([], dtype=np.int32)  # (3,), grid shape while simplex
    # rmsd cluster parameters
    n_top = 30
    n_least = 5
    rmsdcut1 = 0.5
    cutoff_score1 = -0.5
    cutoff_score2 = -0.5
    
    rmsdcut2 = 5.0
    cutoff_clash1 = 0.05
    cutoff_clash2 = 0.15
    cutoff_clash3 = 0.30

    cutoff_score3 = -2.0
    clash_dist1 = 0.5
    clash_dist2 = 1.0
    rscale = 15.0
    gpu_backend = "cpu"
