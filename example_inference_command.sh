#!/bin/bash

<conda path>/bin/torchrun \
    --nnodes=$NNODES \
    --nproc_per_node=$NPROC_PER_NODE \
    --node_rank=$PMI_RANK \
    --rdzv_id=manualtest$JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    <path to>/SIDFold/run_pretrained_openfold.py \
    <path to fasta dir> \
    <path to alphafold mmcif db> \
    --use_precomputed_alignments <path to precomputed alignments> \
    --output_dir <path to output dir> \
    --uniref90_database_path <path to db> \
    --mgnify_database_path <path to db> \
    --pdb70_database_path <path to db> \
    --uniclust30_database_path <path to db> \
    --kalign_binary_path <path to bin> \
    --bfd_database_path <path to db> \
    --hhblits_binary_path <path to bin> \
    --hhsearch_binary_path <path to bin> \
    --jackhmmer_binary_path <path to bin> \
    --neff $NEFF \
    --preset reduced_dbs \
    --config_preset "model_5_multimer_v3" \
    --model_device "cuda" \
    --jax_param_path <path to>/SIDFold/SIDFold_model_weights/model_5_multimer_v3.npz
