clc; clear; close all;


root = 'C:\Users\altas\OneDrive\Desktop\COVID-19_Radiography_Dataset';

covidFiles  = dir(fullfile(root, 'COVID',           'images', '*.png'));
normalFiles = dir(fullfile(root, 'Normal',          'images', '*.png'));
lungFiles   = dir(fullfile(root, 'Lung_Opacity',    'images', '*.png'));
viralFiles  = dir(fullfile(root, 'Viral Pneumonia', 'images', '*.png'));

covidPaths  = fullfile({covidFiles.folder},  {covidFiles.name});
normalPaths = fullfile({normalFiles.folder}, {normalFiles.name});
lungPaths   = fullfile({lungFiles.folder},   {lungFiles.name});
viralPaths  = fullfile({viralFiles.folder},  {viralFiles.name});

allFiles  = [covidPaths, normalPaths, lungPaths, viralPaths];

covidLabels  = repmat(categorical({'COVID'}),           1, numel(covidPaths));
normalLabels = repmat(categorical({'Normal'}),          1, numel(normalPaths));
lungLabels   = repmat(categorical({'Lung_Opacity'}),    1, numel(lungPaths));
viralLabels  = repmat(categorical({'Viral_Pneumonia'}), 1, numel(viralPaths));

allLabels   = [covidLabels, normalLabels, lungLabels, viralLabels];
imds        = imageDatastore(allFiles);
imds.Labels = allLabels';

rng(42);
[~, imdsTemp] = splitEachLabel(imds, 0.70, 'randomized');
[imdsVal, imdsTest] = splitEachLabel(imdsTemp, 0.50, 'randomized');

inputSize = [227 227 3];
augTest = augmentedImageDatastore(inputSize, imdsTest, ...
    'ColorPreprocessing', 'gray2rgb');


load('covid_model_v2.mat', 'trainedNet');
disp('Model yüklendi!')


[YPred, ~] = classify(trainedNet, augTest);
YTest = imdsTest.Labels;

figure('Name','Confusion Matrix','NumberTitle','off');
confusionchart(YTest, YPred, ...
    'Title',         'Confusion Matrix - COVID-19', ...
    'RowSummary',    'row-normalized', ...
    'ColumnSummary', 'column-normalized');
saveas(gcf, 'confusion_matrix.png');


figure('Name','Metrikler','NumberTitle','off');
classes   = {'COVID','Normal','Lung\_Opacity','Viral\_Pneumonia'};
precision = [0.9821, 0.9051, 0.9358, 0.9827];
recall    = [0.9096, 0.9725, 0.8891, 0.8416];
f1        = [0.9444, 0.9376, 0.9119, 0.9067];

x = categorical(classes);
x = reordercats(x, classes);
bar(x, [precision; recall; f1]', 'grouped');
legend('Precision','Recall','F1-Score','Location','southeast');
title('Sınıf Bazlı Performans Metrikleri');
ylabel('Skor');
ylim([0.7 1.0]);
grid on;
saveas(gcf, 'metrikler.png');


figure('Name','Heatmap','NumberTitle','off');
data = [0.9821 0.9096 0.9444;
        0.9051 0.9725 0.9376;
        0.9358 0.8891 0.9119;
        0.9827 0.8416 0.9067];
heatmap({'Precision','Recall','F1-Score'}, ...
        {'COVID','Normal','Lung\_Opacity','Viral\_Pneumonia'}, ...
        data, 'Title','Model Performans Özeti', ...
        'ColorScaling','scaled');
saveas(gcf, 'heatmap_metrikler.png');

fprintf('Tüm grafikler kaydedildi!\n')
fprintf('Ortalama F1  : %.4f\n', mean(f1))
fprintf('Ortalama Prec: %.4f\n', mean(precision))
fprintf('Ortalama Rec : %.4f\n', mean(recall))