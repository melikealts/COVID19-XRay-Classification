function main()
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
    viralLabels = repmat(categorical({'Viral_Pneumonia'}), 1, numel(viralPaths));

    allLabels = [covidLabels, normalLabels, lungLabels, viralLabels];

    imds        = imageDatastore(allFiles);
    imds.Labels = allLabels';

    rng(42);
    [imdsTrain, imdsTemp] = splitEachLabel(imds, 0.70, 'randomized');
    [imdsVal,   imdsTest] = splitEachLabel(imdsTemp, 0.50, 'randomized');

    disp('--- Veri Seti Dağılımı ---')
    disp(countEachLabel(imds))

    
    inputSize = [224 224 3]; 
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

    
    lgraph = layerGraph();

    
    stemLayers = [
        imageInputLayer(inputSize, 'Name', 'Input')
        convolution2dLayer(3, 48, 'Stride', 2, 'Padding', 'same', 'Name', 'Stem_Conv1')
        batchNormalizationLayer('Name', 'Stem_BN1')
        convolution2dLayer(1, 96, 'Stride', 2, 'Padding', 'same', 'Name', 'Stem_Conv2')
        batchNormalizationLayer('Name', 'Stem_BN2')
        geluLayer('Name', 'Stem_GELU')
    ];
    lgraph = addLayers(lgraph, stemLayers);

    
    lgraph = addFireModule(lgraph, 'MP1_Block1', 96);
    lgraph = connectLayers(lgraph, 'Stem_GELU', 'MP1_Block1_BranchF'); 

    
    ds1Layers = [
        convolution2dLayer(3, 192, 'Stride', 2, 'Padding', 'same', 'Name', 'Downsampling_1')
        batchNormalizationLayer('Name', 'DS1_BN')
    ];
    lgraph = addLayers(lgraph, ds1Layers);
    lgraph = connectLayers(lgraph, 'MP1_Block1_BN_Final', 'Downsampling_1'); 

    
    lgraph = addFireModule(lgraph, 'MP2_Block1', 192);
    lgraph = connectLayers(lgraph, 'DS1_BN', 'MP2_Block1_BranchF'); 

    
    ds2Layers = [
        convolution2dLayer(3, 384, 'Stride', 2, 'Padding', 'same', 'Name', 'Downsampling_2')
        batchNormalizationLayer('Name', 'DS2_BN')
    ];
    lgraph = addLayers(lgraph, ds2Layers);
    lgraph = connectLayers(lgraph, 'MP2_Block1_BN_Final', 'Downsampling_2'); 

    
    lgraph = addFireModule(lgraph, 'MP3_Block1', 384);
    lgraph = connectLayers(lgraph, 'DS2_BN', 'MP3_Block1_BranchF'); 

   
    lgraph = addFireModule(lgraph, 'MP3_Block2', 384);
    lgraph = connectLayers(lgraph, 'MP3_Block1_BN_Final', 'MP3_Block2_BranchF'); 

    
    lgraph = addFireModule(lgraph, 'MP3_Block3', 384);
    lgraph = connectLayers(lgraph, 'MP3_Block2_BN_Final', 'MP3_Block3_BranchF'); 

    
    ds3Layers = [
        convolution2dLayer(3, 768, 'Stride', 2, 'Padding', 'same', 'Name', 'Downsampling_3')
        batchNormalizationLayer('Name', 'DS3_BN')
    ];
    lgraph = addLayers(lgraph, ds3Layers);
    lgraph = connectLayers(lgraph, 'MP3_Block3_BN_Final', 'Downsampling_3'); 

    
    lgraph = addFireModule(lgraph, 'MP4_Block1', 768);
    lgraph = connectLayers(lgraph, 'DS3_BN', 'MP4_Block1_BranchF'); 

    
    outputLayers = [
        globalAveragePooling2dLayer('Name', 'GAP')
        fullyConnectedLayer(4, 'Name', 'FC_4Classes')
        softmaxLayer('Name', 'Softmax')
        classificationLayer('Name', 'Output')
    ];
    lgraph = addLayers(lgraph, outputLayers);
    lgraph = connectLayers(lgraph, 'MP4_Block1_BN_Final', 'GAP'); 

    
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

    disp('Özel mimari modeli ile kesintisiz eğitim başlıyor...')
    trainedNet = trainNetwork(augTrain, lgraph, options);
    save('covid_ozel_model.mat', 'trainedNet');
    disp('Model başarıyla eğitildi ve covid_ozel_model.mat olarak kaydedildi!')

    
    [YPred, ~] = classify(trainedNet, augTest);
    YTest = imdsTest.Labels;
    accuracy = mean(YPred == YTest);
    fprintf('\n=== TEST SONUÇLARI ===\n')
    fprintf('Test Doğruluğu (Accuracy): %.2f%%\n', accuracy * 100)

    
    figure('Name','Confusion Matrix','NumberTitle','off');
    confusionchart(YTest, YPred, ...
        'Title',         'Confusion Matrix - COVID-19 Özel Mimari', ...
        'RowSummary',    'row-normalized', ...
        'ColumnSummary', 'column-normalized');
    saveas(gcf, 'confusion_matrix_ozel.png');

    
    classes = categories(YTest);
    precision = zeros(1, numel(classes));
    recall = zeros(1, numel(classes));
    f1 = zeros(1, numel(classes));

    fprintf('\n%-20s %10s %10s %10s\n','Sınıf','Precision','Recall','F1-Score');
    fprintf('%s\n', repmat('-',1,55));

    for i = 1:numel(classes)
        cls = classes{i};
        TP = sum(YPred == cls & YTest == cls);
        FP = sum(YPred == cls & YTest ~= cls);
        FN = sum(YPred ~= cls & YTest == cls);
        
        precision(i) = TP / (TP + FP + eps);
        recall(i)    = TP / (TP + FN + eps);
        f1(i)        = 2 * (precision(i) * recall(i)) / (precision(i) + recall(i) + eps);
        
        fprintf('%-20s %10.4f %10.4f %10.4f\n', cls, precision(i), recall(i), f1(i));
    end

    
    figure('Name','Performans Bar Grafiği','NumberTitle','off');
    x = categorical(classes);
    x = reordercats(x, classes);
    bar(x, [precision; recall; f1]', 'grouped');
    legend('Precision','Recall','F1-Score','Location','southeast');
    title('Sınıf Bazlı Performans Metrikleri (Özel Mimari)');
    ylabel('Skor');
    ylim([0.5 1.0]);
    grid on;
    saveas(gcf, 'metrikler_bar_ozel.png');

   
    figure('Name','Heatmap Özeti','NumberTitle','off');
    heatmap({'Precision','Recall','F1-Score'}, classes, [precision; recall; f1]', ...
            'Title','Model Performans Matrisi Özeti', 'ColorScaling','scaled');
    saveas(gcf, 'heatmap_metrikler_ozel.png');

    fprintf('\nTüm performans grafikleri klasörünüze başarıyla kaydedildi!\n')
end


function lgraph = addFireModule(lgraph, blockName, F)
    branchLayers = [
        dropoutLayer(0, 'Name', [blockName, '_BranchF'])
    ];
    
    branch1 = [
        convolution2dLayer(3, F, 'Padding', 'same', 'Name', [blockName, '_Conv3x3'])
        batchNormalizationLayer('Name', [blockName, '_BN_B1'])
    ];
    branch2 = [
        convolution2dLayer(1, F, 'Padding', 'same', 'Name', [blockName, '_Conv1x1_B2'])
        batchNormalizationLayer('Name', [blockName, '_BN_B2'])
    ];
    
    middleLayers = [
        depthConcatenationLayer(2, 'Name', [blockName, '_Concat'])
        convolution2dLayer(1, 2*F, 'Padding', 'same', 'Name', [blockName, '_ConvMid'])
        geluLayer('Name', [blockName, '_GELU_Mid'])
        convolution2dLayer(1, F, 'Padding', 'same', 'Name', [blockName, '_ConvShort'])
        batchNormalizationLayer('Name', [blockName, '_BN_Short'])
    ];
    
    add1 = additionLayer(2, 'Name', [blockName, '_Add1']);
    
    lowerBranch1 = [
        convolution2dLayer(1, F, 'Padding', 'same', 'Name', [blockName, '_LowerConv1'])
        geluLayer('Name', [blockName, '_GELU_Lower'])
    ];
    lowerBranch2 = [
        convolution2dLayer(1, F, 'Padding', 'same', 'Name', [blockName, '_LowerConv2'])
        reluLayer('Name', [blockName, '_RELU_Lower'])
    ];
    
    add2 = additionLayer(2, 'Name', [blockName, '_Add2']);
    finalBN = batchNormalizationLayer('Name', [blockName, '_BN_Final']);
    
    lgraph = addLayers(lgraph, branchLayers);
    lgraph = addLayers(lgraph, branch1);
    lgraph = addLayers(lgraph, branch2);
    lgraph = addLayers(lgraph, middleLayers);
    lgraph = addLayers(lgraph, add1);
    lgraph = addLayers(lgraph, lowerBranch1);
    lgraph = addLayers(lgraph, lowerBranch2);
    lgraph = addLayers(lgraph, add2);
    lgraph = addLayers(lgraph, finalBN);
    
    lgraph = connectLayers(lgraph, [blockName, '_BranchF'], [blockName, '_Conv3x3']);
    lgraph = connectLayers(lgraph, [blockName, '_BranchF'], [blockName, '_Conv1x1_B2']);
    lgraph = connectLayers(lgraph, [blockName, '_BN_B1'], [blockName, '_Concat/in1']);
    lgraph = connectLayers(lgraph, [blockName, '_BN_B2'], [blockName, '_Concat/in2']);
    lgraph = connectLayers(lgraph, [blockName, '_BN_Short'], [blockName, '_Add1/in1']);
    lgraph = connectLayers(lgraph, [blockName, '_BranchF'], [blockName, '_Add1/in2']); 
    lgraph = connectLayers(lgraph, [blockName, '_Add1'], [blockName, '_LowerConv1']);
    lgraph = connectLayers(lgraph, [blockName, '_Add1'], [blockName, '_LowerConv2']);
    lgraph = connectLayers(lgraph, [blockName, '_GELU_Lower'], [blockName, '_Add2/in1']);
    lgraph = connectLayers(lgraph, [blockName, '_RELU_Lower'], [blockName, '_Add2/in2']);
    lgraph = connectLayers(lgraph, [blockName, '_Add2'], [blockName, '_BN_Final']);
end