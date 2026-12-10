"""
    This program is part of the 'IFORS'-software. It is used to start the
    automatic evaluation of Raman spectra.
    Copyright (C) 2015  authors: N.K. Luensdorf and J.O. Luensdorf

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

import sys, os
import platform
import numpy as np
from os import path

from ifors_optimize_python import (Constraints, norm_and_cut, use_filter,
                                   read_ini, find_noise, no_peak_regions_idx)
from ifors_gui import MainWindow
from ifors_cli import cli
import configparser

def start_fit(config, file_list):

    params = read_ini(config)

    if params[0]['Gui'] == True:
        try:
            import PyQt5.QtWidgets as Qt

        except ImportError:
            print('Module PyQt5 not found, trying PyQt4')
            from PyQt4 import QtGui as Qt

    for filename in file_list:
        name = path.splitext(path.split(filename)[1])[0]
        print(name)

        if filename[-3:] == 'txt' or filename[-3:] == 'dat':
            try:
                data = np.genfromtxt(filename)
            except UnicodeDecodeError:
                data = np.genfromtxt(filename,encoding='ISO-8859-15')

            x = data[:,0]
            y = data[:,1]
        elif filename[-3:] == 'npz':
            data = np.load(filename)
            x, y = data['original_wavenumbers'], data['original_intensities']

        if x[0] > x[-1]:
            x = np.flipud(x)
            y = np.flipud(y)

        if params[0]['smoothing'] == True:
            y = use_filter(y,params[0]['smooth_win_size'])

        dat = norm_and_cut(
            x,y,start_wn=params[0]['start_wn'], stop_wn=params[0]['stop_wn'])

        noise_seg_len = int(len(dat['x_ne'])*0.025)
        constraints = Constraints()

        #if params[0]['enable_regions'] == True:
        #    constraints.no_peak_regions = no_peak_regions_idx(
        #        dat['x_e'],params[4])
        
        constraints.min_signal_width = dat['dist_n'] * params[0]['min_width']
        constraints.max_signal_width = dat[
            'dist_n'] * params[0]['max_width']/dat['dist_e']
        constraints.min_signal_distance = dat['dist_n'] * params[0]['min_dist']
        constraints.baseline_mode = params[0]['baseline_mode']
        constraints.polynom_order = params[0]['polynom_order']
        constraints.window_size = params[0]['window_size']
        constraints.alpha = params[0]['alpha']
        constraints.sigma_threshold = params[0]['sigma_threshold']
        #constraints.noise_intensity = params[0]['noise_intensity']
        constraints.min_signal_intensity = params[
            0]['noise_intensity'] * find_noise(dat['y_ne'], noise_seg_len)
        constraints.max_peak_number = params[0]['max_peak_number']
        constraints.shuffle_peak_pos = params[0]['shuffle_peak_pos']

        seed = params[0]['seed']
        repetitions = params[0]['repetitions']

        if params[0]['Gui'] == True:
            app = Qt.QApplication(sys.argv)
            mainwindow = MainWindow(dat, constraints, seed)
            mainwindow.show()
            app.exec_()

        if params[0]['Cli'] == True:
            cli(dat, repetitions, constraints, name, plot=params[0]['plotting'])
