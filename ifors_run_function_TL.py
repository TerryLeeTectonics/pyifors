#!/usr/bin/env python

#import sys
import os
import platform
import configparser
import argparse
import json
from io import StringIO
from ifors_start_curvefit import start_fit
from ifors_readout import readout
from ifors_estimate_temperature import estimate_temperature

def run_ifors(config_file, option = None, file_list = None, reference_data = None):

    #if len(args.file_list) == 1:
        #print(args.file_list[0])
        #args.file_list = json.loads(args.file_list[0])

    config = configparser.ConfigParser()
    config.read(config_file)

    if platform.system() == 'Windows':
        from glob import glob
        f_list, r_list = [], []
        if file_list is not None:
            for f in file_list:
                f_list += glob(f)
        file_list = f_list
        if reference_data is not None:
            for r in reference_data:
                r_list += glob(r)
        ref_dat = r_list
    else:
        file_list = file_list
        ref_dat = reference_data

    if option == 'cf':
        start_fit(config, file_list)

    if option == 'ro':
        readout(config, file_list)

    if option == 'et':
        estimate_temperature(config, file_list, ref_dat)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config_file', help='configuration file to use')
    parser.add_argument('-o', '--option', choices=['cf', 'ro', 'et'],
                        help='Specify the mode of operation. '
                        '\'cf\' for curve-fitting, \'ro\' for data readout, '
                        '\'et\' for temperature estimation')
    parser.add_argument('-f', '--file_list', nargs='*', help='files to use')
    parser.add_argument('-rd', '--reference_data', nargs='*',
                        help='Specify which reference data to use, '
                        'if \'option\' is set to \'ro\'.')
    args = parser.parse_args()

    run(args.config_file, args.option, args.file_list, args.reference_data)

if __name__ == "__main__":
    main()
