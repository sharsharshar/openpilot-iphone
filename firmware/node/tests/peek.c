// node.c itself, plus the one thing a test cannot reach from outside.
#include <node.c>

void node_test_set_tx_seq(node_t *n, uint32_t seq) { n->tx_seq = seq; }
