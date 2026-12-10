require("tests.nn.module")
require("tests.nn.linear")
require("tests.nn.relu")
require("tests.ops.composites.cross_entropy")
require("tests.optim.sgd")
require("tests.optim.adamw")
require("tests.data.mnist")

print("PASS training layers, cross-entropy gradients, SGD, AdamW, and MNIST batching")
