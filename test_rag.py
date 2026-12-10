import unittest
from rag_app import split_into_chunks, build_index, answer_question

class TestRAG(unittest.TestCase):
    def setUp(self):
        docs = [
            ("c_basics.txt", "A variable stores data in a named memory location. In C, int stores whole numbers."),
            ("loops.txt", "A for loop repeats a block of code while its condition is true.")
        ]
        self.chunks, self.vectorizer, self.matrix = build_index(docs)

    def test_chunking(self):
        self.assertTrue(split_into_chunks("A short test document."))

    def test_retrieval(self):
        result = answer_question("What does a variable do?", self.chunks, self.vectorizer, self.matrix)
        self.assertTrue(result["found"])
        self.assertEqual(result["passages"][0]["source"], "c_basics.txt")

    def test_not_in_documents(self):
        result = answer_question("What is the capital of Mars?", self.chunks, self.vectorizer, self.matrix)
        self.assertFalse(result["found"])

if __name__ == "__main__":
    unittest.main()
