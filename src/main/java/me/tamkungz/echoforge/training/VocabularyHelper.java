package me.tamkungz.echoforge.training;

import java.util.HashMap;
import java.util.Map;

public class VocabularyHelper {
    // Define the set of valid characters the model can recognize (must match the training phase)
    private static final String VALID_CHARACTERS =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ" +
                    "abcdefghijklmnopqrstuvwxyz" +
                    "1234567890\n,;.!?:'\"/\\|_@#$%^&*~`+-=<>()[]{} ";

    private static final Map<Character, Integer> charToIndex = new HashMap<>();
    private static final Map<Integer, Character> indexToChar = new HashMap<>();

    static {
        for (int i = 0; i < VALID_CHARACTERS.length(); i++) {
            char c = VALID_CHARACTERS.charAt(i);
            charToIndex.put(c, i);
            indexToChar.put(i, c);
        }
    }

    /** Returns the vocabulary size. */
    public static int getVocabularySize() {
        return VALID_CHARACTERS.length();
    }

    /**
     * Returns the index of character c.
     * If not found, returns 0 (default to the first character in VALID_CHARACTERS).
     */
    public static int getCharIndex(char c) {
        return charToIndex.getOrDefault(c, 0);
    }

    /**
     * Returns the character for the given index.
     * If index is out of range, returns a space character.
     */
    public static char getChar(int index) {
        return indexToChar.getOrDefault(index, ' ');
    }
}

