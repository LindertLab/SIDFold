# Copyright 2022 AlQuraishi Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Converts OpenFold .pt checkpoints into AlphaFold .npz ones, which can then be
# used to run inference using DeepMind's JAX code.
import argparse

import numpy as np
import torch

from openfold.config import model_config
from openfold.model.model import AlphaFold
from openfold.utils.import_weights import (
    Param, 
    ParamType, 
    generate_translation_dict, 
    process_translation_dict,
    import_openfold_weights_
)
from openfold.utils.tensor_utils import tree_map


def reshape_fn(of_param, af_weight):
    transformations = {
        ParamType.LinearWeight: lambda w: w.transpose(-1, -2),
        ParamType.LinearWeightMHA: lambda w: w.transpose(-1, -2).reshape(af_weight.shape),
        ParamType.LinearMHAOutputWeight: lambda w: w.transpose(-1, -2).reshape(af_weight.shape),
        ParamType.LinearBiasMHA: lambda w: w.reshape(af_weight.shape),
        ParamType.LinearWeightOPM: lambda w: w.transpose(-1, -2).reshape(af_weight.shape),
        ParamType.Other: lambda w: w,
    }

    if(of_param.stacked):
        of_weight = torch.stack([torch.Tensor(p) for p in of_param.param])
    else:
        of_weight = torch.Tensor(of_param.param)
    
    return transformations[of_param.param_type](of_weight)


def transfer(of_dict, af_weight_template, donor_template):
    for k in of_dict:
        if(type(of_dict[k]) == dict):
            transfer(of_dict[k], af_weight_template[k], donor_template[k])
        else:
            if("structure_module" not in k):
            #if(("evoformer/template_embedding" in k) or ("evoformer/template_single_embedding" in k) or ("evoformer/template_projection" in k) or ("triangle_multiplication" in k)):
                np.copyto(af_weight_template[k], donor_template[k])
            else:
                print('pass')
                #reshaped = reshape_fn(of_dict[k], af_weight_template[k])
                #reshaped = reshaped.detach().numpy()
                #np.copyto(af_weight_template[k], reshaped)

def main(args):
    d = torch.load(args.of_pt_path)
    #print(d.keys())
    d = {k.replace("model.",""): v for k, v in d.items()} #RMB added this line
    d = {k.replace("structure_module.ipa.linear_q_points.linear.linear","structure_module.ipa.linear_q_points.linear"): v for k, v in d.items()}
    config = model_config(args.config_preset)
    model = AlphaFold(config, '', 'train')
    import_openfold_weights_(model=model, state_dict=d) #RMB added this line
    translation = generate_translation_dict(model, args.config_preset, is_multimer=True)
    translation = process_translation_dict(translation)
    print('model loaded')
    af_weight_template = np.load(args.template_npz_path)
    SID_weight_template = np.load('/u/home/m/mbolz13/project-lindert/openfold_data/checkpoints/SIDFold_3_epochs/model_5_multimer_v3.npz')
    print("templates loaded")
    af_weight_template = {k:v for k,v in af_weight_template.items() if k in translation}
    SID_weight_template = {k:v for k,v in SID_weight_template.items() if k in translation}
    zero = lambda n: n 
    donor_weight_template = tree_map(zero, af_weight_template, np.ndarray)
    SID_weight_template = tree_map(zero, SID_weight_template, np.ndarray)
    #print(af_weight_template.keys())
    zero = lambda n: n * 0
    #af_weight_template = {k:v for k,v in af_weight_template.items() if k in translation}
    af_weight_template = tree_map(zero, af_weight_template, np.ndarray)
    #print(my_weight_template.keys())
    
    unique_to_dict1 = set(af_weight_template.keys()) - set(translation.keys())
    print("unique keys", unique_to_dict1)
    unique_to_dict2 = set(translation.keys()) - set(af_weight_template.keys())
    print("unique_keys", unique_to_dict2)
    #for item in my_weight_template.keys():
    #    dif = my_weight_template[item] == af_weight_template[item]
    #    check = dif.all()
    #    if check:
    #        print("this weight is the same", item)
    #    else:
    #        print("this weight is different", item)
    transfer(translation, SID_weight_template, donor_weight_template)
    
    unique_to_dict1 = set(af_weight_template.keys()) - set(donor_weight_template.keys())
    print("post translation unique keys", unique_to_dict1)
    check_arrays(translation, SID_weight_template, donor_weight_template)
    np.savez(args.out_path, **SID_weight_template)

def check_arrays(of_dict, af_weight_template, donor_weight_template):    
    for k in of_dict:
        if(type(of_dict[k]) == dict):
            check_arrays(af_weight_template[k], donor_weight_template[k])
        else:
            #dif = donor_weight_template[k] == af_weight_template[k]
            #check = dif.all()
            if ((np.average(af_weight_template[k]) == 0)):
                print(af_weight_template[k], donor_weight_template[k])
            if ((np.average(af_weight_template[k]) == 1)):
                print(af_weight_template[k], donor_weight_template[k])
            if np.array_equal(af_weight_template[k], donor_weight_template[k]):
                print("post translation weights are the same", k)
            if not np.array_equal(af_weight_template[k], donor_weight_template[k]):
                #if(np.average(af_weight_template[k] - donor_weight_template[k]) >= 0.0000001):
                #print("post translation this weight is different", k)
                #if((np.average(donor_weight_template[k]) != 0) and (np.average(donor_weight_template[k]) != 0.999)):
                print("post translation this weight is different", k, np.average(af_weight_template[k] - donor_weight_template[k]))
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "of_pt_path", type=str, help="Path to OpenFold .pt checkpoint file"
    )
    parser.add_argument(
        "config_preset", type=str, help="The corresponding config preset"
    )
    parser.add_argument(
        "out_path", type=str, help="Path for output .npz file"
    )
    parser.add_argument(
        "--template_npz_path",
        type=str,
        default="",
        help="""Path to an AlphaFold checkpoint w/ a superset of the OF
        checkpoint's parameters. params_model_1_ptm.npz always works.
        """
        )
    args = parser.parse_args()
    main(args)
