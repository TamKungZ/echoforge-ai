package me.tamkungz.echoforge.util;

import java.util.Scanner;

import me.tamkungz.echoforge.core.ChatbotManager;
import me.tamkungz.echoforge.core.ChatbotProfile;

public class ChatbotTester {
    public static void main(String[] args) {
        String modelPath = args.length >= 1 ? args[0] : "test-models/checkpoint_epoch_1900.zip";
        String profileName = args.length >= 2 ? args[1] : "Alice";
        String profilePrompt = args.length >= 3
                ? args[2]
                : "Alice is a helpful assistant who answers clearly and concisely.";

        ChatbotManager manager;
        try {
            manager = new ChatbotManager(modelPath);
        } catch (RuntimeException ex) {
            System.err.println("Failed to start chatbot: " + ex.getMessage());
            System.err.println("Usage: java ... ChatbotTester [modelPath] [profileName] [profilePrompt]");
            System.err.println("Default modelPath tries: test-models/checkpoint_epoch_1900.zip");
            return;
        }

        // Use a profile with personality
        manager.registerProfile(new ChatbotProfile(
                profileName,
                profilePrompt
        ));

        Scanner scanner = new Scanner(System.in);
        String input;

        System.out.println("Chat with " + profileName + " (type 'exit' to quit)");

        while (true) {
            System.out.print("> You: ");
            input = scanner.nextLine();
            if (input.equalsIgnoreCase("exit")) break;
            if (input.trim().isEmpty()) {
                System.out.println(profileName + ": Please type something first.");
                continue;
            }

            String response = manager.sendMessage(profileName, input);
            System.out.println(profileName + ": " + response);
        }

        System.out.println("Chat ended.");
    }
}

