"""
    This program is part of the 'IFORS'-software. It is used to extract the
    data of the curve-fit.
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
import configparser
import matplotlib as mpl
#matplotlib.use('qt5Agg')
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('classic')
import matplotlib.cm as cm
import matplotlib.lines as mlines
import sys
from os import path

from ifors_optimize_python import pseudo_voigt, plotting, read_ini

def remove_mineral_peaks(signal, mineral_peaks):
    peaks_to_remove = []
    for peak in mineral_peaks:
        peak_idx = np.where((mineral_peaks[peak][0] < signal[:,6]) & (
            signal[:,6] < mineral_peaks[peak][1]))[0]
        if len(peak_idx) > 0:
            peaks_to_remove = np.concatenate((peaks_to_remove, peak_idx))
    
    peaks_to_remove = np.unique(peaks_to_remove).astype(int)
    signal = np.delete(signal, peaks_to_remove, axis=0)

    return signal

def check_G_band(fit,orig_wn):
    idx_G_band = np.where((1500 < orig_wn) & (orig_wn < 1700))[0]
    x_interp = np.linspace(orig_wn[idx_G_band][0],
                           orig_wn[idx_G_band][-1],num=1024)
    interp_G_band = np.interp(x_interp,orig_wn[idx_G_band],fit[idx_G_band])
    scaled_G_band = interp_G_band/max(interp_G_band)
    sum_scaled_G_band = sum(scaled_G_band)

    idx2 = np.where((1610 < x_interp) & (x_interp < 1630))[0]
    idx3 = np.where((1575 < x_interp) & (x_interp < 1595))[0]

    return np.mean(scaled_G_band[idx3])/np.mean(scaled_G_band[idx2])

def results(models,orig_wn, wavenumbers, intensity, baselines, params):
    """This function computes the RAR, STA, width of the D-band and 
    position of the G-band."""
    results = {'RAR': [],
               'D_STA': [],
               'G_STA': [],
               'D_G_ratio': [],
               'g_positions': [],
               'd_positions': [],
               'width_D': [],
               'ratings': [],
               'g_factors': []}

    STA_start = params[1]['STA_range_start']
    STA_stop = params[1]['STA_range_stop']
    STA_num_pts = 512#abs(STA_stop - STA_start)
    print('number of datapoints for STA: ', STA_num_pts)

    for j,model in enumerate(models):
        selection = STA_start < model[:,6]#initial 1000
        signal = model[selection,:]
        selection = signal[:,6] < STA_stop#initial 1800
        signal = signal[selection,:]

        idx = np.where((1300 < signal[:,6]) & (signal[:,6] < 1450))[0]
        idx_D = np.where((1300 < orig_wn) & (orig_wn < 1450))[0]
        idx_G = np.where((1450 < orig_wn) & (orig_wn < 1650))[0]
        idx_signal_region = np.where(
            (STA_start < orig_wn) & (orig_wn < STA_stop))[0]

        sum_curve = pseudo_voigt(signal, wavenumbers)
        D_STA = (sum_curve/max(sum_curve[idx_D]))[idx_signal_region]
        G_STA = (sum_curve/max(sum_curve[idx_G]))[idx_signal_region]

        x_interp = np.linspace(orig_wn[idx_signal_region][0],
                               orig_wn[idx_signal_region][-1],
                               num=STA_num_pts)
        D_STA_interp = np.interp(x_interp, orig_wn[idx_signal_region], D_STA)
        G_STA_interp = np.interp(x_interp,orig_wn[idx_signal_region], G_STA)

        results['D_STA'].append(np.sum(D_STA_interp))
        results['G_STA'].append(np.sum(G_STA_interp))

        bl_cor_intensity = intensity - baselines[j]
        center_d = np.where(bl_cor_intensity == 
                            bl_cor_intensity[idx_D][np.argmax(
                                bl_cor_intensity[idx_D])])[0]
        center_g = np.where(bl_cor_intensity == 
                            bl_cor_intensity[idx_G][np.argmax(
                                bl_cor_intensity[idx_G])])[0]
        results['g_positions'].append(orig_wn[center_g])
        results['d_positions'].append(orig_wn[center_d])
        results['D_G_ratio'].append(sum_curve[center_d]/sum_curve[center_g])

        results['g_factors'].append(check_G_band(sum_curve, orig_wn))
        results['ratings'].append(
            np.sum((intensity - (sum_curve + baselines[j]))**2))

        if len(idx) > 0:
            area_D1 = signal[:,4][idx]
            area_D1 = area_D1[np.argmax(signal[:,0][idx])]
            area_all = sum(signal[:,4])
            results['RAR'].append((area_all-area_D1)/area_D1)

            width_D1 = signal[:,3][idx]
            width_D1 = width_D1[np.argmax(signal[:,0][idx])]
            results['width_D'].append(width_D1)
        else:
            print('No function in the D-band. RAR and width_D set to zero!')
            results['RAR'].append(0)
            results['width_D'].append(0)

    return results

def G_D_distance(x,y):
    # computes the distance between the G-band and the D-band
    values1 = np.where((1250 < x) & (x < 1450))[0]
    values2 = np.where((1450 < x) & (x < 1650))[0]

    idx1, idx2 = np.argmax(y[values1]), np.argmax(y[values2])
    x1, x2 = x[values1], x[values2]
    distance = x2[idx2] - x1[idx1]
    return distance

def peak_centers(x, model):
    """Because the x-vector is normalized in ifors.py the peak-positions 
    in wavenumbers need to be recovered. This function returns the indices
    of the peak center values."""
    centers = model[:,2]
    idx = []
    for center in centers:
        idx.append(np.argmin(abs(x-center)))
    return idx

def corrected_models(x,xx,models,mineral_phases,mineral_peaks):
    """The model matrices are corrected for the wavenumber value of the peak
    centers and the area values of the peaks are appended to the model."""
    models_corrected = []
    resolution_x = np.mean(np.diff(x))
    resolution_xx = np.mean(np.diff(xx))
    for j,model in enumerate(models):
        areas = []
        widths = []

        for idx, peak in enumerate(model):
            a = np.abs(peak[1])/(1. + np.abs(peak[1]))
            b = 1 - a
            area = peak[0] * (a/(1. +((xx-peak[2])/peak[3])**2) +
                                np.exp(-np.log(2)*((xx-peak[2])/peak[3])**2)*b)
            areas.append(np.sum(area))
            widths.append((peak[3]/resolution_xx) * resolution_x)

        areas = np.array(areas)
        widths = np.array(widths)
        model = np.column_stack((model,areas))
        model = np.column_stack((model,widths))

        idx = peak_centers(xx,model)
        model = np.column_stack((model, x[idx]))
        model = model[model[:,6].argsort()]

        if mineral_phases == True:
            models_corrected.append(remove_mineral_peaks(model,mineral_peaks))
        else:
            models_corrected.append(model)

    return models_corrected

def cm_readout(x,y,xx,yy,baselines,new_models,name,print_mode,params,f1,f2,f3):
    dist = G_D_distance(x,y)
    output = results(new_models,x,xx,yy,baselines,params)

    for idx, (new_model, RAR, width_D, D_STA, G_STA, d_position, g_position, 
              D_G_ratio, baseline, rating, g_factor) in enumerate(zip(
                  new_models, output['RAR'], output['width_D'], output['D_STA'],
                  output['G_STA'], output['d_positions'], output['g_positions'],
                  output['D_G_ratio'], baselines, output['ratings'],
                  output['g_factors'])):

        f2.write('%s_eval_%s %.3f %.3f %.3f %.3f %.3f %.3f\n'%(
            name, idx+1, D_STA, G_STA, g_factor,
            d_position, g_position, D_G_ratio, ))

        fit = pseudo_voigt(new_model,xx)
        fit_bl = fit+baseline
        rating = np.sum((yy-fit_bl)**2)

        if print_mode == 'line':
            f1.write('%s_eval_%s '%(name, idx+1))
            for num, row in enumerate(new_model):
                shape = np.abs(row[1])/(1 + np.abs(row[1]))
                f1.write('%.3f %.3f %.3f %.3f %.3f '%(
                    row[0],shape,row[4],row[5],row[6]))
            f1.write('\n')

        if print_mode == 'block':
            for num, row in enumerate(new_model):
                shape = np.abs(row[1])/(1 + np.abs(row[1]))
                f1.write('%s_eval_%s_func_%s %.3f %.3f %.3f %.3f %.3f\n'%(
                    name,idx+1,num+1,row[0],shape,row[4],row[5],row[6]))
            f1.write('\n')

    f3.write('%s ' '%.3f ' '%.3f ' '%.3f ' '%.3f '\
            '%.3f ' '%.3f ' '%.3f ' '%.3f ' '%.3f ' '%.3f ' '%.3f ' \
            '%.3f ' '\n'%(
                 name,
                 np.mean(output['D_STA']),np.std(output['D_STA']),
                 np.mean(output['G_STA']), np.std(output['G_STA']),
                 np.mean(output['g_factors']), np.std(output['g_factors']),
                 np.mean(output['d_positions']), np.std(output['d_positions']),
                 np.mean(output['g_positions']), np.std(output['g_positions']),
                 np.mean(output['D_G_ratio']), np.std(output['D_G_ratio'])))

def only_peak_parameters(xx,yy,models,baselines,name,print_mode,f4):

    for idx, (model,baseline) in enumerate(zip(models,baselines)):

        fit = pseudo_voigt(model,xx) + baseline
        rating = np.sum((yy-fit)**2)

        if print_mode == 'line':
            f4.write('%s_eval_%s '%(name, idx+1))
            for num, row in enumerate(model):
                shape = np.abs(row[1])/(1 + np.abs(row[1]))
                f4.write('%.3f %.3f %.3f %.3f %.3f '%(
                    row[0],shape,row[4],row[5],row[6]))
            f4.write('\n')

        if print_mode == 'block':
            for num, row in enumerate(model):
                shape = np.abs(row[1])/(1 + np.abs(row[1]))
                f4.write('%s_eval_%s_func_%s %.3f %.3f %.3f %.3f %.3f\n'%(
                    name,idx+1,num+1,row[0],shape,row[4],row[5],row[6]))
            f4.write('\n')

def fitted_data_values(x,xx,yy,models,baselines,name):
    nx = np.expand_dims(x, axis=1)
    ny = np.expand_dims(yy, axis=1)
    nxy = np.concatenate((nx,ny),axis=1)
    head_line = 'Raman_shift_[cm-1] Intensity_[a.u.] '

    for idx, (model, baseline) in enumerate(zip(models, baselines)):
        baseline = np.expand_dims(baseline, axis=1)
        nxy = np.concatenate((nxy,baseline),axis=1)
        head_line = head_line + 'eval_%s_bl '%(idx+1)
        for i in range(model.shape[0]):
            peak = pseudo_voigt(model[i:i+1,:], xx)
            peak = np.expand_dims(peak, axis=1)
            nxy = np.concatenate((nxy,peak),axis=1)
            head_line = head_line + 'eval_%s_f%s '%(idx+1, i+1)

    np.savetxt('ifors_fitted_values_%s.fit'%(name),nxy,fmt='%.4f',
               header=head_line,comments='')

def plotting(x, xx, yy , models, baselines, name):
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
    ax1.plot(x, yy, color='black', label='spectrum data')
    func_handles = []
    func_labels =[]

    for idx, model in enumerate(models):
        baseline = baselines[idx]
        current_color = cm.gist_rainbow(colors[idx])

        plt.plot(x, pseudo_voigt(model, xx) + baseline,
                 color=current_color, alpha=1, 
                 label='fitted data - eval. no. %s'%(idx+1))
        plt.plot(x, baseline, color=current_color, ls='-.',
                 alpha=0.75, label='baseline - eval. no. %s'%(idx+1))

        func_handles.append(
            mlines.Line2D([],[],color=current_color, alpha=0.5))
        func_labels.append('PV function - eval. no. %s'%(idx+1))

        for i in range(model.shape[0]):
            ny = pseudo_voigt(model[i:i+1,:] ,xx)
            plt.plot(x, ny, color=current_color, alpha=0.5)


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
    plt.savefig('%s.pdf'%(name), facecolor=figure.get_facecolor(),
                bbox_inches=0)
    plt.savefig('%s.png'%(name),facecolor=figure.get_facecolor(),
                bbox_inches=0)
    plt.close()
    plt.clf()

def readout(config, file_list):
    """If Raman bands of minerals are present in the carbonaceous material
    spectrum and you are only interested in the CM signal, set 'mineral_phases'
    to True. Then select in the 'remove_mineral_peaks'-function the Raman shift
    intervals of the mineral Raman bands you want to exclude from the
    STA-computation."""

    params = read_ini(config)

    mineral_phases = params[1]['mineral_phases']
    mineral_peaks = params[2]
    plot_results = params[1]['plot_results']
    print_mode = params[1]['print_mode']

    if params[1]['Cm_readout'] == True:
        f1 = open('ifors_peaks.fit','w')
        f2 = open('ifors_all_data.fit','w')
        f3 = open('ifors_averaged_data.fit','w')

        f1.write('sample scaled_intensity shape area hwhm_[cm-1] center_[cm-1]')
        f1.write('\n')

        f2.write(('sample D_STA G_STA G_shape_factor '
            'Dmax_pos Gmax_pos Dmax/Gmax-ratio'))
        f2.write('\n')

        f3.write(('sample D_STA(mean) std G_STA(mean) std '
            'G_shape_factor(mean) std '
            'Dmax_pos(mean) std '
            'Gmax_pos(mean) std '
            'Dmax/Gmax-ratio(mean) std '))
        f3.write('\n')

    if params[1]['Peak_parameters'] == True:
        f4 = open('ifors_peaks.fit','w')
        f4.write('%s %s %s %s %s %s\n'%('sample','scaled_intensity', 'shape', 
                                        'area', 'hwhm_[cm-1]', 'center_[cm-1]'))

    for filename in file_list:

        data = np.load(filename)
        x_e = data['original_wavenumbers']
        y_e = data['original_intensities']
        x_ne = data['scaled_wavenumbers']
        y_ne = data['scaled_intensities']

        name = path.splitext(path.split(filename)[1])[0]
        baselines, peak_parameters = data['baselines'], data['peak_parameters']
        print(name)

        new_models = corrected_models(x_e, x_ne,
                                      peak_parameters, mineral_phases,
                                      mineral_peaks)
        if params[1]['Cm_readout'] == True:
            cm_readout(x_e, y_e, x_ne, y_ne, baselines,new_models,name,
                       print_mode, params, f1,f2,f3)
            f1.write('\n')
            f2.write('\n')

        if params[1]['Peak_parameters'] == True:
            only_peak_parameters(x_ne, y_ne,
                                 new_models,baselines,name,print_mode,f4)
            f4.write('\n')

        if params[1]['Fitted_values'] == True:
            fitted_data_values(x_e, x_ne, y_ne,
                               new_models,baselines,name)

        if plot_results == True:
            plotting(x_e, x_ne, y_ne,
                     new_models, baselines, name)

    if params[1]['Cm_readout'] == True:
        f1.close()
        f2.close()
        f3.close()
    if params[1]['Peak_parameters'] == True:
        f4.close()

if __name__ == '__main__':
    main()
