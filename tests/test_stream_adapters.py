from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from streams.tasks import (
    Document, next_label_document, partition_documents, teacher_document,
    text_documents, training_rows, windows,
)
from utils.train_partition import DatasetPartition


class StreamAdapterTests(unittest.TestCase):
    def setUp(self):
        self.document = Document('doc', 'train', np.arange(5).reshape(-1, 1),
                                 labels=('a', 'b', 'c', 'd', 'e'))
        self.teacher = np.array([[10 + i, 20 + i] for i in range(5)])

    def test_next_labels_follow_activity_and_stop_with_the_document(self):
        result = next_label_document(self.document, self.teacher)
        self.assertEqual(result.labels, tuple("bcde"))
        np.testing.assert_array_equal(result.values, self.teacher[:4])
        with self.assertRaises(ValueError):
            next_label_document(self.document, self.teacher[:-1])

    def test_teacher_preserves_document_and_rejects_bad_activity(self):
        result = teacher_document(self.document, self.teacher)
        self.assertEqual(result.document_id, 'doc')
        self.assertEqual(result.split, 'train')
        self.assertEqual(result.labels, ('a', 'b', 'c', 'd', 'e'))
        np.testing.assert_array_equal(result.values, np.arange(5).reshape(-1, 1))
        np.testing.assert_array_equal(result.targets, self.teacher)
        for bad in (np.arange(5), np.zeros((4, 2))):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                teacher_document(self.document, bad)

    def test_windows_and_training_rows_have_time_ordered_targets(self):
        document = teacher_document(self.document, self.teacher)
        examples = list(windows([document], context=2, horizon=2))
        self.assertEqual(len(examples), 2)
        self.assertEqual([w.cut for w in examples], [2, 3])
        self.assertEqual([w.document_id for w in examples], ['doc', 'doc'])
        self.assertEqual([w.split for w in examples], ['train', 'train'])
        self.assertEqual(examples[0].future_labels, ('c', 'd'))
        x, y = training_rows(examples, objective='path')
        np.testing.assert_array_equal(x, [[0, 1], [1, 2]])
        np.testing.assert_array_equal(y, [[12, 22, 13, 23], [13, 23, 14, 24]])
        end_x, end_y = training_rows(examples, objective='endpoint')
        np.testing.assert_array_equal(end_x, x)
        np.testing.assert_array_equal(end_y, [[13, 23], [14, 24]])

    def test_text_adapter_fits_training_only_and_preserves_labels(self):
        class Tokenizer:
            def __init__(self):
                self.fitted = None

            def fit(self, texts):
                self.fitted = list(texts)

            def encode(self, text):
                return text.split()

        tokenizer = Tokenizer()
        def encode(labels):
            return np.array([[len(label), ord(label[0])] for label in labels])

        docs = list(text_documents({'a': 'one two', 'empty': ''},
                                   {'b': 'secret'}, tokenizer=tokenizer, encode=encode))
        self.assertEqual(tokenizer.fitted, ['one two', ''])
        self.assertEqual([(d.document_id, d.split, d.labels) for d in docs],
                         [('a', 'train', ('one', 'two')), ('b', 'test', ('secret',))])
        np.testing.assert_array_equal(docs[0].values, [[3, 111], [3, 116]])
        np.testing.assert_array_equal(docs[1].values, [[6, 115]])

    def test_text_adapter_rejects_overlap_and_bad_encoding(self):
        class Tokenizer:
            def fit(self, texts):
                pass
            def encode(self, text):
                return text.split()

        with self.assertRaises(ValueError):
            list(text_documents({'same': 'a'}, {'same': 'b'}, tokenizer=Tokenizer(),
                                encode=lambda labels: np.ones((len(labels), 1))))
        for bad in (lambda labels: np.ones((len(labels) + 1, 2)),
                    lambda labels: np.ones(len(labels))):
            with self.subTest(encoder=bad), self.assertRaises(ValueError):
                list(text_documents({'a': 'one two'}, {}, tokenizer=Tokenizer(), encode=bad))

    def test_partition_adapter_preserves_ids_splits_and_labels(self):
        partition = DatasetPartition(training_ids=['a', 'empty'], testing_ids=['b'],
                                     training_set=[['red', 'blue'], []],
                                     testing_set=[['green']], vocab=None, tokenizer=None)
        docs = list(partition_documents(partition, lambda labels: np.array(
            [[len(label)] for label in labels])))
        self.assertEqual([(d.document_id, d.split, d.labels) for d in docs],
                         [('a', 'train', ('red', 'blue')), ('b', 'test', ('green',))])
        np.testing.assert_array_equal(docs[0].values, [[3], [4]])
        np.testing.assert_array_equal(docs[1].values, [[5]])

    def test_partition_adapter_rejects_unaligned_ids(self):
        partition = DatasetPartition(training_ids=['a', 'b'], testing_ids=[],
                                     training_set=[['red']], testing_set=[],
                                     vocab=None, tokenizer=None)
        with self.assertRaises(ValueError):
            list(partition_documents(partition, lambda labels: np.ones((len(labels), 1))))

    def test_training_rows_rejects_test_split(self):
        train = self.document
        test = Document('other', 'test', np.arange(5).reshape(-1, 1))
        examples = list(windows([train, test], context=2, horizon=2))
        with self.assertRaises(ValueError):
            training_rows(examples)


if __name__ == '__main__':
    unittest.main()
