# SPDX-License-Identifier: Apache-2.0

"""Check which dimension the parser removes after promoting a MatMul vector."""

import unittest

import onnx
from onnx import TensorProto, helper
import tensorrt as trt


class MatMulVectorTest(unittest.TestCase):
    def check_shape(self, lhs, rhs, expected):
        def value(name, shape):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

        graph = helper.make_graph(
            [helper.make_node("MatMul", ["a", "b"], ["y"])],
            "vector_matmul",
            [value("a", lhs), value("b", rhs)],
            [value("y", expected)],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=10
        )
        onnx.checker.check_model(model, full_check=True)

        logger = trt.Logger(trt.Logger.ERROR)
        with trt.Builder(logger) as builder, builder.create_network(0) as network:
            with trt.OnnxParser(network, logger) as parser:
                self.assertTrue(
                    parser.parse(model.SerializeToString()),
                    [str(parser.get_error(i)) for i in range(parser.num_errors)],
                )
                shape = tuple(network.get_output(0).shape)
        self.assertEqual(shape, tuple(-1 if d is None else d for d in expected))

    def test_leading_unit_batch_dimension(self):
        # A leading 1 can be squeezed successfully but changes later broadcasts.
        self.check_shape([1], [1, 2, 1, 1], [1, 2, 1])

    def test_vector_times_batched_matrix(self):
        self.check_shape([3], [2, 3, 4], [2, 4])

    def test_dynamic_batch_dimension(self):
        self.check_shape([3], [None, 2, 3, 4], [None, 2, 4])

    def test_vector_times_matrix(self):
        self.check_shape([3], [3, 4], [4])

    def test_batched_matrix_times_vector(self):
        self.check_shape([2, 4, 3], [3], [2, 4])


if __name__ == "__main__":
    unittest.main()
