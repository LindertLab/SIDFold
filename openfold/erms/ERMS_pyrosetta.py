from __future__ import print_function

import optparse    # for option sorting

from pyrosetta import *
pyrosetta.init()
from pyrosetta.rosetta import *
import numpy as np
import math
import random
import copy

import os

def calc_prob(x_,a_,b_):
    if b_ <= -10000:
        b_ = -10000
    if b_ >= 10000:
        b_ = 10000
    return ((-1.0 / (1.0 + math.exp(a_*(x_- b_)) )) + 1)

def read_complex_type(symm_file):
    with open(symm_file, 'r') as file:
        lines = [line.rstrip() for line in file]
        iter_val = 0
        edges = []
        let_edges = []
        for line in lines:
            if iter_val == 0:
                n_chains = len(lines[0].split())
                nodes = np.array(lines[0].split())
                iter_val += 1
            else:
                n_edges = (len(line.split())+1)/4
                chain_dict = {}
                for i in range(0,n_chains):
                    chain_dict[i] = str(nodes[i])
                temp_line = line
                let_edges.append(line.split(' '))
                for key, val in chain_dict.items():
                    temp_line = temp_line.replace(val, str(key))
                edges.append(temp_line.split(' '))
                iter_val += 1
    return n_chains, nodes, n_edges, edges, let_edges, chain_dict

def read_ERMS(erms_file):
    ACE_list = []
    with open(erms_file, 'r') as file:
        lines = [line.rstrip() for line in file]
        for line in lines:
            curr_line = line.split()
            ACE_list.append(int(curr_line[0]))
    ACE_vector = np.array(ACE_list)
    return ACE_vector

def calc_B_values(pose, edges_, A_, n_chains_):
    w_SA = 0.488748
    w_PRE = -457.753
    w_int = -1488.57
    nres = pose.total_residue()
    sequence = pose.sequence()
    pdb_info = pose.pdb_info()
    chains = [pdb_info.chain(i) for i in range(1, nres + 1)]
    unique_chains = []
    for c in chains:
        if c not in unique_chains:
            unique_chains.append(c)
    B_list = []
    for i in range(0,len(edges_)):
        interface_1 = str(edges_[i][0])
        iam = pyrosetta.rosetta.protocols.analysis.InterfaceAnalyzerMover(interface_1, True, pyrosetta.rosetta.core.scoring.ScoreFunctionFactory.create_score_function("ref2015"), False, False, False)
        iam.apply(pose)
        int_data = iam.get_all_data()
        dSASA_vec = int_data.dSASA
        dSASA = dSASA_vec[1]
        int_data_per = iam.get_all_per_residue_data()
        PRE_vec = int_data_per.regional_avg_per_residue_energy_int
        PRE = PRE_vec[1]
        B_list.append(w_SA*dSASA + w_PRE*PRE + w_int)
    B_vec = np.array(B_list)
    if (n_chains_ == 2):
        is_DS = False
        for j in range(1,3):
            current_chain = pose.split_by_chain(j)
            num_res = current_chain.size()
            DS = 0
            for k in range(1, int(num_res)+1):
                for l in range(1, int(num_res)+1):
                    if current_chain.residue(k).is_bonded(l):
                        if not current_chain.residue(k).is_polymer_bonded(l):
                            DS += 1
            if (DS > 0):
                is_DS = True
                A_ = 0.015 
    return B_vec, A_

def simulate_ERMS(ACE_vector_, B_vector_, n_chains_, edges_, A_, nodes_):
    n_sims = 1000
    iter_val = 0
    ERMS_prediction = np.zeros((len(ACE_vector_),n_chains_), dtype=float)
    for x in np.nditer(ACE_vector_):
        PB_list = []
        n_complexes_all = []
        for j in np.nditer(B_vector_):
            PB_list.append(calc_prob(x, A_, j))
        for i in range(1, n_sims):
            edges_copy = copy.deepcopy(edges_)
            graph = np.zeros((len(B_vector_),n_chains_,n_chains_), dtype=int)
            edge_graph = np.zeros((n_chains_,n_chains_), dtype=int)
            for k in range(0, len(B_vector_)): #might need +1
                for l in range (0, len(edges_copy[k])): #might need +1
                    random_num = random.random() 
                    chains = edges_copy[k][l].split('_')
                    graph[k,int(chains[0]),int(chains[1])] += 1
                    if (random_num < float(PB_list[k])):
                        graph[k,int(chains[0]),int(chains[1])] -= 1
                row_sum = np.sum(graph[0],axis=0).tolist()
                col_sum = np.sum(graph[0],axis=1).tolist()
                row_list, col_list = np.nonzero(graph[0])
                n_complexes = np.zeros((n_chains_), dtype=int)
                
                for l in range(0,n_chains_):
                    if ((int(row_sum[l]) + int(col_sum[l])) == 0):
                        n_complexes[0] += 1 
                        edges_copy[k] = [w for w in edges_copy[k] if not (str(l) in w)]
                if (len(edges_copy[k])) == 1:
                    n_complexes[1] += 1
                if (len(edges_copy[k])) > 1:
                    merged_list = []
                    for edge in edges_copy[k].copy():
                        chains = edge.split('_')
                        indexes = []
                        for chain in chains:
                            index_list = [w for w, value in enumerate(edges_copy[k]) if str(chain) in value]
                            for index in index_list:
                                indexes.append(index)
                        indexes = list(dict.fromkeys(indexes))
                        if (len(indexes) > 1):
                            for index in indexes:
                                merged_list.append(edges_copy[k][int(index)])
                        else:
                            n_complexes[1] += 1
                            edges_copy[k].pop(int(index))
                    merged_list = list(dict.fromkeys(merged_list))
                    com_index = len(merged_list)
                    if com_index > n_chains_-1:
                        com_index = n_chains_-1
                    n_complexes[com_index] += 1
                n_complexes_all.append(n_complexes)
        avg_complexes = []
        for j in range(0, n_chains_):
            avg_complexes.append(0.0)
        for j in range(0,len(n_complexes_all)):
            for k in range(0,n_chains_):
                avg_complexes[k] += n_complexes_all[j][k]
        for j in range(0,n_chains_):
            avg_complexes[j] = avg_complexes[j]/n_sims
        if (iter_val==0):
            for j in range(0,n_chains_):
                if (j == 0):
                    ERMS_prediction[iter_val,j] = 1.0
                else:
                    ERMS_prediction[iter_val,j] = 0.0
        else:
            for j in range(0,n_chains_):
                ERMS_prediction[iter_val,n_chains_-1-j] = (avg_complexes[j])*(j+1)/n_chains_
        iter_val += 1
        row_sum = np.sum(ERMS_prediction,axis=1).tolist()
        for i in range(0,ERMS_prediction.shape[0]):
            for j in range(0,ERMS_prediction.shape[1]):
                if float(row_sum[i]) != 0:
                    ERMS_prediction[i,j] = float(ERMS_prediction[i,j]) / float(row_sum[i])
    return ERMS_prediction

def output_results(ACE_, ERMS_, path_):
    with open(path_, 'w') as f:
        for i in range(0, ACE_.shape[0]):
            f.write(str(ACE_[i])+'\t')
            for j in range(0, ERMS_.shape[1]):
                if j == ERMS_.shape[1]-1:
                    f.write(str(ERMS_[i,j])+'\n')
                else:
                    f.write(str(ERMS_[i,j])+'\t')

def run_erms(pdb_filename, symm_filename, erms_data, output_path):
    pose = Pose()
    pose_from_file(pose, pdb_filename)
    nchains, nodes, n_edges, edges, let_edges, chain_list = read_complex_type(symm_filename)
    ACE_vector = read_ERMS(erms_data)
    A = 0.0025
    B_vector, A = calc_B_values(pose, let_edges, A, nchains)
    ERMS_Prediction = simulate_ERMS(ACE_vector, B_vector, nchains, edges, A, nodes)
    output_results(ACE_vector, ERMS_Prediction, output_path)

def main():
    parser = optparse.OptionParser()
    parser.add_option('--pdb_filename', dest = 'pdb_filename',
            default = '1pga.pdb',    # default example PDB
            help = 'the PDB file')
    parser.add_option('--symm_filename', dest = 'symm_filename', 
            default = '',    # default example PDB
            help = 'the file containing the interface connectivity')
    parser.add_option('--erms_data', dest = 'erms_data',                                                                    
            default = '',    # default example PDB 
            help = 'the file containing the ERMS data')
    parser.add_option('--output_path', dest = 'output_path',
            default = './ERMS.out',
            help = 'full path for the output file')
    (options,args) = parser.parse_args()
    pdb_filename = options.pdb_filename
    symm_filename = options.symm_filename
    erms_data = options.erms_data
    output_path = options.output_path
    pose = Pose()
    pose_from_file(pose, pdb_filename)
    nchains, nodes, n_edges, edges, let_edges, chain_list = read_complex_type(symm_filename)
    ACE_vector = read_ERMS(erms_data)
    A = 0.0025
    B_vector, A = calc_B_values(pose, let_edges, A, nchains)
    ERMS_Prediction = simulate_ERMS(ACE_vector, B_vector, nchains, edges, A, nodes)
    output_results(ACE_vector, ERMS_Prediction, output_path)

#if __name__ == "__main__":
#    main()
