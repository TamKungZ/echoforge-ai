package me.tamkungz.echoforge.training;

import com.opencsv.CSVReader;
import com.opencsv.exceptions.CsvValidationException;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.layers.LSTM;
import org.deeplearning4j.nn.conf.layers.RnnOutputLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.nd4j.common.primitives.Pair;
import me.tamkungz.echoforge.data.PairDataSetIterator;

import java.io.*;
import java.nio.file.Paths;
import java.util.*;

public class TrainingExecutor {
    public static void main(String[] args) throws Exception {
        // Default values
        String dataPath = "src/test/resources/dataset/gemini_data.csv";
        String modelOutput = "src/test/resources/models/foundation_model.zip";
        int numEpochs = 3000;

        // Override if args provided
        if (args.length >= 1) dataPath = args[0];
        if (args.length >= 2) modelOutput = args[1];
        if (args.length >= 3) numEpochs = Integer.parseInt(args[2]);

        File outputFile = new File(modelOutput);
        File outputDir = outputFile.getParentFile();
        if (outputDir != null && !outputDir.exists() && !outputDir.mkdirs()) {
            throw new IOException("Cannot create model output directory: " + outputDir.getAbsolutePath());
        }

        // Model hyperparameters
        final int VECTOR_SIZE       = VocabularyHelper.getVocabularySize();
        final int HIDDEN_LAYER_SIZE = 512;
        final int BATCH_SIZE        = 4;
        final int SEQ_LENGTH        = 64;

        System.out.println("Loading dataset from: " + dataPath);
        List<String[]> samples = loadCsvDataset(dataPath);

        // Prepare dataset
        List<Pair<INDArray, INDArray>> dataPairs = new ArrayList<>();
        for (String[] pair : samples) {
            INDArray input  = stringToOneHotMatrix(pair[0].toLowerCase(), SEQ_LENGTH);
            INDArray output = stringToOneHotMatrix(pair[1].toLowerCase(), SEQ_LENGTH);
            dataPairs.add(new Pair<>(input, output));
        }
        DataSetIterator iterator = new PairDataSetIterator(dataPairs, BATCH_SIZE);

        // Build model
        System.out.println("Building model...");
        MultiLayerConfiguration conf = new NeuralNetConfiguration.Builder()
                .seed(123)
                .weightInit(WeightInit.XAVIER)
                .updater(new Adam(0.005))
                .list()
                .layer(new LSTM.Builder()
                        .nIn(VECTOR_SIZE).nOut(HIDDEN_LAYER_SIZE)
                        .activation(Activation.TANH)
                        .build())
                .layer(new RnnOutputLayer.Builder()
                        .nIn(HIDDEN_LAYER_SIZE).nOut(VECTOR_SIZE)
                        .activation(Activation.SOFTMAX)
                        .lossFunction(LossFunctions.LossFunction.MCXENT)
                        .build())
                .build();

        MultiLayerNetwork model = new MultiLayerNetwork(conf);
        model.init();

        // Training
        System.out.println("Starting training for " + numEpochs + " epochs...");
        for (int epoch = 1; epoch <= numEpochs; epoch++) {
            iterator.reset();
            model.fit(iterator);

            System.out.println("Epoch " + epoch + " complete.");

            if (epoch % 100 == 0) {
                String parent = Paths.get(modelOutput).getParent() == null ? "." : Paths.get(modelOutput).getParent().toString();
                String ckptPath = Paths.get(parent, "checkpoint_epoch_" + epoch + ".zip").toString();
                model.save(new File(ckptPath), true);
                System.out.println("Checkpoint saved: " + ckptPath);
            }
        }

        // Save model
        model.save(new File(modelOutput), true);
        System.out.println("Training complete. Model saved to: " + modelOutput);
    }

    private static List<String[]> loadCsvDataset(String filePath) throws IOException, CsvValidationException {
        List<String[]> result = new ArrayList<>();
        try (CSVReader csvReader = new CSVReader(new FileReader(filePath))) {
            String[] nextLine;
            boolean isFirst = true;
            while ((nextLine = csvReader.readNext()) != null) {
                if (isFirst) { isFirst = false; continue; }
                if (nextLine.length >= 2) {
                    result.add(new String[]{nextLine[0], nextLine[1]});
                }
            }
        }
        return result;
    }

    private static INDArray stringToOneHotMatrix(String text, int maxLength) {
        INDArray arr = Nd4j.zeros(1, VocabularyHelper.getVocabularySize(), maxLength);
        for (int i = 0; i < Math.min(text.length(), maxLength); i++) {
            int idx = VocabularyHelper.getCharIndex(text.charAt(i));
            arr.putScalar(new int[]{0, idx, i}, 1.0);
        }
        return arr;
    }
}

