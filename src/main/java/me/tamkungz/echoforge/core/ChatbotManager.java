package me.tamkungz.echoforge.core;

import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import me.tamkungz.echoforge.training.VocabularyHelper;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Manage model loading and create chatbot responses.
 */
public class ChatbotManager {
    private final MultiLayerNetwork model;
    private final Map<String, ChatbotProfile> profiles = new ConcurrentHashMap<>();
    private final Random rng = new Random();

    /**
     * Load a model from a file within resources
     * @param modelPath path, such as "test-models/foundation_model.zip" or filesystem path
     */
    public ChatbotManager(String modelPath) {
        try (InputStream modelStream = openModelStream(modelPath)) {
            File temp = File.createTempFile("chatbot_model", ".zip");
            temp.deleteOnExit();
            Files.copy(modelStream, temp.toPath(), StandardCopyOption.REPLACE_EXISTING);
            this.model = MultiLayerNetwork.load(temp, true);
            System.out.println("Model loaded from: " + modelPath);
        } catch (IOException e) {
            throw new RuntimeException("Failed to load model: " + e.getMessage(), e);
        }
    }

    private InputStream openModelStream(String modelPath) throws IOException {
        String[] candidateResources = new String[] {
                modelPath,
                "test-models/" + stripLeadingSlash(modelPath),
                "models/" + stripLeadingSlash(modelPath)
        };

        for (String candidate : candidateResources) {
            InputStream resourceStream = getClass().getClassLoader().getResourceAsStream(candidate);
            if (resourceStream != null) {
                return resourceStream;
            }
        }

        Path[] candidateFiles = new Path[] {
                Paths.get(modelPath),
                Paths.get("src/test/resources/models", new File(modelPath).getName()),
                Paths.get("src/main/resources/models", new File(modelPath).getName())
        };

        for (Path candidate : candidateFiles) {
            if (Files.exists(candidate)) {
                return Files.newInputStream(candidate);
            }
        }

        throw new FileNotFoundException("Model not found in resources/filesystem: " + modelPath);
    }

    private String stripLeadingSlash(String text) {
        if (text == null || text.isEmpty()) return text;
        if (text.startsWith("/") || text.startsWith("\\")) {
            return text.substring(1);
        }
        return text;
    }

    public void registerProfile(ChatbotProfile profile) {
        profiles.put(profile.name(), profile);
        System.out.println("Registered profile: " + profile.name());
    }

    public String sendMessage(String profileName, String userInput) {
        ChatbotProfile profile = profiles.get(profileName);
        if (profile == null) return "[Error] Profile not found: " + profileName;

        String prompt = profile.persona() + "\n\nUser: " + userInput + "\nAI:";
        model.rnnClearPreviousState();

        INDArray input = toOneHotSequence(prompt);
        model.rnnTimeStep(input);

        StringBuilder sb = new StringBuilder();
        INDArray nextInput = getLastCharInput(prompt);
        int maxLen = 100;

        for (int i = 0; i < maxLen; i++) {
            INDArray output = model.rnnTimeStep(nextInput);
            INDArray distribution = output.get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.point(0));

            int sampledIdx = sampleFromDistribution(distribution.toDoubleVector());
            char c = VocabularyHelper.getChar(sampledIdx);
            if (c == '\n') break;

            sb.append(c);

            nextInput.assign(0);
            nextInput.putScalar(new int[]{0, sampledIdx, 0}, 1.0);
        }

        return sb.toString().trim();
    }

    private INDArray toOneHotSequence(String text) {
        int vocabSize = VocabularyHelper.getVocabularySize();
        INDArray arr = Nd4j.zeros(1, vocabSize, text.length());
        for (int i = 0; i < text.length(); i++) {
            int idx = VocabularyHelper.getCharIndex(text.charAt(i));
            arr.putScalar(new int[]{0, idx, i}, 1.0);
        }
        return arr;
    }

    private INDArray getLastCharInput(String text) {
        int vocabSize = VocabularyHelper.getVocabularySize();
        INDArray arr = Nd4j.zeros(1, vocabSize, 1);
        int idx = VocabularyHelper.getCharIndex(text.charAt(text.length() - 1));
        arr.putScalar(new int[]{0, idx, 0}, 1.0);
        return arr;
    }

    private int sampleFromDistribution(double[] dist) {
        double r = rng.nextDouble(), sum = 0;
        for (int i = 0; i < dist.length; i++) {
            sum += dist[i];
            if (r <= sum) return i;
        }
        return dist.length - 1;
    }
}


