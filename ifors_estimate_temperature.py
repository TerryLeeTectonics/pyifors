import matplotlib.pyplot as plt
plt.style.use('classic')
import numpy as np
import scipy as sp
import scipy.stats as spst
import scipy.odr as ODR
import sys
import configparser

from ifors_optimize_python import read_ini


def lin_model(B,x):
    return B[0] * x + B[1]

def cubic_model(B,x):
    return B[0] * x**3 + B[1] * x**2 + B[2] * x + B[3]

def orthogonal_regr(x,y,sx,sy,model):
    if model == lin_model:
        ini_par = [0, 0]
    if model == cubic_model:
        ini_par = [1, 1, 1, 1]
    odr_model = ODR.Model(model)
    odr_data = ODR.RealData(x,y,sx=sx,sy=sy)
    odr_run = ODR.ODR(odr_data, odr_model, beta0 = ini_par)
    odr_output = odr_run.run()

    regr_coefs = odr_run.output.beta
    se_coefs = odr_run.output.sd_beta
    regr_line = model(regr_coefs, x)
    ss_res = np.sum((y-regr_line)**2)
    ss_tot = np.sum((y-np.mean(y))**2)

    print('\nregression coefficients:\n')
    print('coefficients: ', regr_coefs, '\nstandard errors: ', se_coefs)
    print('\nunweighted r2: %.3f'%(1-(ss_res/ss_tot)))
    return [regr_coefs, se_coefs]

def conf_pred_intervals(x,y,x_input,regr_coefs,prob1, prob2, model):
    regr_line = model(regr_coefs, x)
    ss_res = np.sum((y-regr_line)**2)

    mean_x = np.mean(x)
    n = len(x)
    t1 = -1 * spst.t.ppf((1-prob1)/2.,n-2)
    t2 = -1 * spst.t.ppf((1-prob2)/2.,n-2)

    confs = t1 * np.sqrt((ss_res/(n-2))*(1.0/n  + ((x_input-mean_x)**2)/
                                                 ((np.sum(x**2)-
                                                  n*(mean_x**2)))))

    pred = t2 * np.sqrt((ss_res/(n-2))*(1+1.0/n  + ((x_input-mean_x)**2)/
                                                 ((np.sum(x**2)-
                                                  n*(mean_x**2)))))

    estimate = model(regr_coefs, x_input)
    return [estimate, abs(confs), abs(pred)]


def plot_calibration_data(
    x, y, x_err, y_err, regr_coefs, p1, p2, selected_model):
    new_x = np.linspace(min(x)-10, max(x)+10, 500)
    data = conf_pred_intervals(
        x, y, new_x, regr_coefs, p1, p2, selected_model)

    ax1 = plt.subplot(111)

    ax1.plot(new_x, data[0], 'g-', label='orthogonal distance regression line')
    ax1.plot(new_x, data[0] + data[1], 'r-', label='%.2f conf. int.'%(p1))
    ax1.plot(new_x, data[0] - data[1], 'r-')
    ax1.plot(new_x, data[0] + data[2], 'k-', label='%.2f pred. int.'%(p2))
    ax1.plot(new_x, data[0] - data[2], 'k-')
    ax1.errorbar(x ,y, xerr=x_err, yerr= y_err, fmt='bo', ms=4,
                 label='reference_series_data')
    ax1.set_ylim((0,700))
    plt.xlabel('STA')
    plt.ylabel('Temperature [°C]')
    plt.legend(fontsize='small')
    plt.title('Reference Data')
    plt.show()

def load_ref_data(data, p1, p2, plotting, selected_model):
    """sort data by temperature"""
    sort_idx = data[:,0].argsort()
    sorted_data = data[sort_idx]

    temp, temp_err = sorted_data[:,0], sorted_data[:,1]
    d_sta, d_sta_err = sorted_data[:,2], sorted_data[:,3]
    g_sta, g_sta_err = sorted_data[:,4], sorted_data[:,5]
    g_shape, g_shape_std = sorted_data[:,6], sorted_data[:,7]

    """check if g_shape_factor is less or greater than 3.0 and join D_STA with
    G_STA"""
    d_sta_idx = np.where(g_shape < 3.0)[0]
    g_sta_idx = np.where(g_shape > 3.0)[0]
    sta = np.concatenate((d_sta[d_sta_idx], g_sta[g_sta_idx]))
    sta_err = np.concatenate((d_sta_err[d_sta_idx], g_sta_err[g_sta_idx]))

    """compute regression coefficients"""
    regr_coefs = orthogonal_regr(sta, temp, sta_err, temp_err, selected_model)

    if plotting == True:
        plot_calibration_data(
            sta, temp, sta_err, temp_err, regr_coefs[0], p1, p2, selected_model)

    output = {
        'sta':sta,
        'sta_err':sta_err,
        'temp':temp,
        'temp_err':temp_err,
        'regr_coefs':regr_coefs[0],
        'se_regr_coefs':regr_coefs[1]}
    return output

def estimate_temperature(config, file_list, reference_data):

    params = read_ini(config)

    """set confidence levels for confidence intervals (p1) and prediction
    intervals (p2)"""
    p1 = params[3]['p1']
    p2 = params[3]['p2']
    selected_model = params[3]['model']
    plot = params[3]['plot']

    f1 = open('calib_curve_coefs.txt','w')

    if selected_model == 'linear':
        model = lin_model
    if selected_model == 'cubic':
        model = cubic_model

    """import reference_series_data and sample_data"""

    if file_list != None or len(file_list) > 0:

        ref_data = load_ref_data(np.genfromtxt(reference_data[0], skip_header=1,
        usecols=(1,2,3,4,5,6,7,8), encoding='latin1'), p1, p2, plot, model)

        if selected_model == 'linear':
            f1.write('Slope SE Intercept SE\n'
                '%.3f %.3f %.3f %.3f'%(ref_data['regr_coefs'][0],
                                       ref_data['se_regr_coefs'][0],
                                       ref_data['regr_coefs'][1],
                                       ref_data['se_regr_coefs'][1]))

        if selected_model == 'cubic':
            f1.write('Polynom coefficients\n')
            for idx, coef in enumerate(ref_data['regr_coefs']):
                f1.write('coef_%i se_coef_%i '%(idx+1, idx+1))
            f1.write('\n')
            for coef, se in zip(
                ref_data['regr_coefs'], ref_data['se_regr_coefs']):
                f1.write('%.3e %.3e '%(coef, se))

        f2 = open('temperature_estimates.txt','w')

        f2.write('sample est._Temp.[°C] uncertainty conf_int_lvl:%.2f '
                 'pred_int_lvl:%.2f\n'%(p1,p2))

        for filename in file_list:
            sample_name = np.genfromtxt(filename, skip_header=1, usecols=(0),
                                        dtype=str)

            sample_data = np.genfromtxt(filename, skip_header=1,
                                        usecols=(1,3,5))

            if sample_data.ndim == 1:
                sample_data = np.array(sample_data,ndmin=2)
                sample_name = [sample_name]

            for idx,(name, d_sta, g_sta, g_factor
                     ) in enumerate(zip(sample_name, sample_data[:,0],
                                        sample_data[:,1], sample_data[:,2])):
                if g_factor <= 3.0:
                    sta = d_sta
                if g_factor > 3.0:
                    sta = g_sta

                results = conf_pred_intervals(ref_data['sta'], ref_data['temp'],
                                              sta, ref_data['regr_coefs'],
                                              p1, p2, model)
                f2.write('%s %i %i\n'%(name, results[0], results[2]))
        f2.close()

    if file_list == None or len(file_list) == 0:
        ref_data = load_ref_data(np.genfromtxt(reference_data[0], skip_header=1,
        usecols=(1,2,3,4,5,6,7,8)), p1, p2, plot, model)

        if selected_model == 'linear':
            f1.write('Slope SE Intercept SE\n'
                '%.3f %.3f %.3f %.3f'%(ref_data['regr_coefs'][0],
                                       ref_data['se_regr_coefs'][0],
                                       ref_data['regr_coefs'][1],
                                       ref_data['se_regr_coefs'][1]))

        if selected_model == 'cubic':
            f1.write('Polynom coefficients\n')
            for idx, coef in enumerate(ref_data['regr_coefs']):
                f1.write('coef_%i se_coef_%i '%(idx+1, idx+1))
            f1.write('\n')
            for coef, se in zip(
                ref_data['regr_coefs'], ref_data['se_regr_coefs']):
                f1.write('%.3e %.3e '%(coef, se))

        q1 = str(input('\nDo you want a temperature point estimate? (y/n): '))

        if q1 == 'yes' or q1 == 'y':
            sta_input = float(input('\nType your STA value here: '))
            results = conf_pred_intervals(ref_data['sta'], ref_data['temp'],
                                          sta_input, ref_data['regr_coefs'],
                                          p1, p2, model)
            print(('\nEstimated temperature: %.1f +- %i '
                   '(based on %.2f pred. int.)'%(results[0], results[2], p2)))
        else:
            print('\nGoodbye!')

    f1.close()

if __name__ == '__main__':
    main()
