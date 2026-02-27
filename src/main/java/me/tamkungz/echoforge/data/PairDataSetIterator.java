package me.tamkungz.echoforge.data;

import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.common.primitives.Pair;

import java.util.ArrayList;
import java.util.List;

public class PairDataSetIterator implements DataSetIterator {
    private final List<Pair<INDArray, INDArray>> data;
    private final int batchSize;
    private int cursor = 0;

    public PairDataSetIterator(List<Pair<INDArray, INDArray>> data, int batchSize) {
        this.data = data;
        this.batchSize = batchSize;
    }

    @Override
    public boolean hasNext() {
        return cursor < data.size();
    }

    @Override
    public DataSet next() {
        return next(batchSize);
    }

    @Override
    public DataSet next(int num) {
        int end = Math.min(cursor + num, data.size());
        List<INDArray> inputs = new ArrayList<>();
        List<INDArray> labels = new ArrayList<>();

        for (int i = cursor; i < end; i++) {
            inputs.add(data.get(i).getFirst());
            labels.add(data.get(i).getSecond());
        }

        INDArray inputArr = org.nd4j.linalg.factory.Nd4j.concat(0, inputs.toArray(new INDArray[0]));
        INDArray labelArr = org.nd4j.linalg.factory.Nd4j.concat(0, labels.toArray(new INDArray[0]));

        cursor = end;
        return new DataSet(inputArr, labelArr);
    }

    @Override
    public void reset() {
        cursor = 0;
    }

    @Override public int inputColumns()        { return (int) data.get(0).getFirst().size(1); }
    @Override public int totalOutcomes()       { return (int) data.get(0).getSecond().size(1); }
    @Override public boolean resetSupported()  { return true; }
    @Override public boolean asyncSupported()  { return false; }
    @Override public int batch()               { return batchSize; }
    @Override public List<String> getLabels()  { return null; }
    @Override public void setPreProcessor(org.nd4j.linalg.dataset.api.DataSetPreProcessor preProcessor) {}
    @Override public org.nd4j.linalg.dataset.api.DataSetPreProcessor getPreProcessor() { return null; }
}

