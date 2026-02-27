package me.tamkungz.echoforge.training;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class VocabularyHelperTest {

    @Test
    void vocabularySizeShouldBePositive() {
        assertTrue(VocabularyHelper.getVocabularySize() > 0);
    }

    @Test
    void knownCharacterShouldMapConsistently() {
        int index = VocabularyHelper.getCharIndex('A');
        assertEquals('A', VocabularyHelper.getChar(index));
    }

    @Test
    void unknownCharacterShouldFallbackToDefaultIndex() {
        int index = VocabularyHelper.getCharIndex('é');
        assertEquals(0, index);
    }

    @Test
    void outOfRangeIndexShouldReturnSpace() {
        assertEquals(' ', VocabularyHelper.getChar(-1));
        assertEquals(' ', VocabularyHelper.getChar(99999));
    }
}

