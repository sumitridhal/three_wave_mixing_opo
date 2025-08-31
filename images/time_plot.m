clc; clear all; close all;clear;
set(0,'defaulttextinterpreter','latex');
set(0,'defaultLegendInterpreter','latex');
set(0,'defaultAxesTickLabelInterpreter','latex');
set(0,'defaultAxesFontSize',16.5)
sr = [];
si=[];
c=3e14;
signal=[];
Eta=[];
l=5000; %crystal length
lamdaP=0.532; %pump wavelength
T=57; % deg temp


for i = 9999
    filename1 = sprintf('output_signal_%d_r.dat', i);
    filename2 = sprintf('output_signal_%d_i.dat', i);

    data1 = load(filename1);
    data2 = load(filename2);

    sr = [sr; data1];
    si=[si;data2];
end

signal_field= sr + 1i*si;

a=length(signal_field);
trt = 85.6226e-12;
SIZE=2^14; 
dt= trt/SIZE;
intensity = abs(signal_field).^2;
phase=angle(signal_field);
time=0:dt:a*dt-dt;


plot(time/10^(-12),intensity,'LineWidth',1); 
xlabel('Time (ps)', 'Interpreter', 'latex')
 ylabel('Normalized Signal Intensity', 'Interpreter', 'latex')

box on; grid on;

