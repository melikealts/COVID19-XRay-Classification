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

allLabels = [covidLabels, normalLabels, lungLabels, viralLabels];
imds        = imageDatastore(allFiles);
imds.Labels = allLabels';

rng(42);
[imdsTrain, imdsTemp] = splitEachLabel(imds, 0.70, 'randomized');
[imdsVal,   imdsTest] = splitEachLabel(imdsTemp, 0.50, 'randomized');

disp(countEachLabel(imds))


inputSize = [227 227 3];

augmenter = imageDataAugmenter(...
    'RandXReflection', true, ...
    'RandRotation',    [-20, 20], ...
    'RandXScale',      [0.85, 1.15], ...
    'RandYScale',      [0.85, 1.15]);

augTrain = augmentedImageDatastore(inputSize, imdsTrain, ...
    'DataAugmentation',   augmenter, ...
    'ColorPreprocessing', 'gray2rgb');

augVal  = augmentedImageDatastore(inputSize, imdsVal,  ...
    'ColorPreprocessing', 'gray2rgb');

augTest = augmentedImageDatastore(inputSize, imdsTest, ...
    'ColorPreprocessing', 'gray2rgb');


net    = squeezenet;
lgraph = layerGraph(net);

numClasses = 4;

newConv = convolution2dLayer(1, numClasses, ...
    'Name',                  'new_conv', ...
    'WeightLearnRateFactor', 10, ...
    'BiasLearnRateFactor',   10);

newClassLayer = classificationLayer('Name','new_classoutput');

lgraph = replaceLayer(lgraph, 'conv10', newConv);
lgraph = replaceLayer(lgraph, 'ClassificationLayer_predictions', newClassLayer);


options = trainingOptions('adam', ...
    'MiniBatchSize',       32, ...
    'MaxEpochs',           15, ...
    'InitialLearnRate',    1e-4, ...
    'LearnRateSchedule',   'piecewise', ...
    'LearnRateDropFactor', 0.1, ...
    'LearnRateDropPeriod', 7, ...
    'Shuffle',             'every-epoch', ...
    'ValidationData',      augVal, ...
    'ValidationFrequency', 50, ...
    'Plots',               'training-progress', ...
    'Verbose',             true);

disp('Eğitim başlıyor...')
trainedNet = trainNetwork(augTrain, lgraph, options);
save('covid_model_v2.mat', 'trainedNet');
disp('Model kaydedildi!')


[YPred, ~] = classify(trainedNet, augTest);
YTest = imdsTest.Labels;

accuracy = mean(YPred == YTest);
fprintf('\n=== TEST SONUÇLARI ===\n')
fprintf('Test Accuracy: %.2f%%\n', accuracy * 100)

figure('Name','Confusion Matrix','NumberTitle','off');
confusionchart(YTest, YPred, ...
    'Title',         'Confusion Matrix - COVID-19', ...
    'RowSummary',    'row-normalized', ...
    'ColumnSummary', 'column-normalized');


classes = categories(YTest);
fprintf('\n%-20s %10s %10s %10s\n','Sınıf','Precision','Recall','F1-Score');
fprintf('%s\n', repmat('-',1,55));

for i = 1:numel(classes)
    cls = classes{i};
    TP = sum(YPred == cls & YTest == cls);
    FP = sum(YPred == cls & YTest ~= cls);
    FN = sum(YPred ~= cls & YTest == cls);
    precision = TP / (TP + FP + eps);
    recall    = TP / (TP + FN + eps);
    f1        = 2 * (precision * recall) / (precision + recall + eps);
    fprintf('%-20s %10.4f %10.4f %10.4f\n', cls, precision, recall, f1);
end