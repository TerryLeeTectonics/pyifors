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
import sys
import time
import platform
import matplotlib as mpl
import matplotlib.pyplot as plt
plt.style.use('classic')
import matplotlib.cm as cm
import matplotlib.lines as mlines
import numpy as np
from os import path

from ifors_ifors import (search, optimize_model, PseudoVoigtModel)
from ifors_optimize_python import pseudo_voigt, plotting

def cli(data, repetitions, constraints, name, plot=False):
    t = time.time()
    Pmodel = PseudoVoigtModel(data['x_ne'], data['y_ne'], constraints)
    models = []
    baselines = []
    peak_parameters = []

    for i in range(repetitions):
        np.random.seed(i)
        for model, base in search(Pmodel, algorithm=optimize_model):
            pass
        models.append(model)
        baselines.append(model._baseline)
        peak_parameters.append(model._data)

    #peak_parameters = np.array(peak_parameters, dtype = object) # Modded by TL
    # ***Added by TL: When there's no fit, it won't make an array
    max_len = max(p.shape[0] for p in peak_parameters)
    padded = []
    for p in peak_parameters:
        pad_rows = max_len - p.shape[0]
        if pad_rows > 0:
            pad = np.full((pad_rows, p.shape[1]), np.nan)
            p = np.vstack([p, pad])
        padded.append(p)
    peak_parameters = np.array(padded)
    #***
    
    baselines = np.array(baselines)
    print('duration %.2f' % (time.time() - t))

    np.savez('fit_%s.npz'%(name),
                original_wavenumbers = data['x_e'],
                original_intensities = data['y_e'],
                scaled_wavenumbers = data['x_ne'],
                scaled_intensities = data['y_ne'],
                peak_parameters = peak_parameters,
                baselines = baselines)

    if plot == True:
        plotting(data, models, baselines, name)
    print('Done')

def plotting(data, models, baselines, name):
    # instantiate figure
    figure = plt.figure(figsize=(9,7),facecolor='1')
    ax1 = figure.add_subplot(111)

    # define figure properties
    box1 = ax1.get_position()
    ax1.set_position([box1.x0, box1.y0, box1.width, box1.height * 0.9])
    if int(mpl.__version__[0]) >= 2:
        ax1.set_facecolor('0.75')
    else:
        ax1.set_axis_bgcolor('0.75')
    ax1.set_title('%s'%(name), fontsize='x-small')
    ax1.set_ylabel('Scaled intensity [a.u.]')
    ax1.tick_params(axis='both', which='major', labelsize='small')
    ax1.tick_params(axis='both', which='minor', labelsize='x-small')
    ax1.set_xlabel('Raman shift $\mathregular{[cm^{-1}]}$')

    colors = np.linspace(0.,1.,num=len(models))

    # plot data
    ax1.plot(data['x_e'], data['y_ne'], color='black', label='spectrum data')
    func_handles = []
    func_labels =[]

    for idx,j in enumerate(models):
        baseline = j._baseline
        current_color = cm.gist_rainbow(colors[idx])

        plt.plot(data['x_e'],pseudo_voigt(j._data, data['x_ne']) + baseline,
                 color=current_color, alpha=1, 
                 label='fitted data - eval. no. %s'%(idx+1))
        plt.plot(data['x_e'], baseline, color=current_color, ls='-.',
                 alpha=0.75, label='baseline - eval. no. %s'%(idx+1))

        func_handles.append(
            mlines.Line2D([],[],color=current_color, alpha=0.5))
        func_labels.append('PV function - eval. no. %s'%(idx+1))

        for i in range(j._data.shape[0]):
            ny = pseudo_voigt(j[i:i+1,:] ,data['x_ne'])
            plt.plot(data['x_e'], ny, color=current_color, alpha=0.5)


    # setup legend
    handles, labels = ax1.get_legend_handles_labels()
    for handle, label in zip(func_handles, func_labels):
        handles.append(handle)
        labels.append(label)

    legend = ax1.legend(handles, labels, bbox_to_anchor=(0.0, 1.05, 1.0,1.205),
                        loc=3, ncol=4, mode='expand', fontsize='x-small',
                        borderaxespad=0.0)
    if int(mpl.__version__[0]) >= 2:
        legend.get_frame().set_facecolor(ax1.get_facecolor())
    else:
        legend.get_frame().set_facecolor(ax1.get_axis_bgcolor())

    if len(models) > 5:
        ax1.set_position([box1.x0, box1.y0,
                          box1.width * 0.5, box1.height * 0.9])

        legend = ax1.legend(handles, labels,
                            loc=(1.1,0.0),
                            ncol=2, mode='expand', fontsize='xx-small',
                            borderaxespad=0.0)
        if int(mpl.__version__[0]) >= 2:
            legend.get_frame().set_facecolor(ax1.get_facecolor())
        else:
            legend.get_frame().set_facecolor(ax1.get_axis_bgcolor())

    # save figure
    #plt.savefig('fit_%s.pdf'%(name), facecolor=figure.get_facecolor(),
    #            bbox_inches=0)
    plt.savefig('fit_%s.png'%(name),facecolor=figure.get_facecolor(),
                bbox_inches=0)
    plt.clf()
    plt.close(figure)
