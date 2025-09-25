import os
import pickle
import torch
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from graphbase.graphbase import GraphBase


class LinkPrediction(GraphBase):
    """
    A class for performing link prediction on graphs using embeddings.

    Inherits from GraphBase.

    Parameters
    ----------
    seed : int, optional
        Random seed for reproducibility (default is 45).

    Methods
    -------
    prepare_dataset(target_folder, fold)
        Prepare positive and negative samples for training and testing.
    read_samples(file_path)
        Load previously saved samples from a pickle file.
    predict(...)
        Predict scores for test samples and compute evaluation metrics.
    """

    def __init__(self, seed=45):
        """Initialize the LinkPrediction class and set random seeds."""
        super().__init__()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def __create_negative_samples(self, triplestore):
        """
        Generate negative samples for link prediction.

        Parameters
        ----------
        triplestore : list
            List of positive triples (edges).

        Returns
        -------
        list
            Generated negative samples.
        """
        nodes = max(set(torch.cat((self.g_train[0], self.g_train[2]), dim=0))) + 1
        edges = max(set(self.g_train[1])) + 1

        existing_edges = {frozenset(edge) for edge in map(tuple, triplestore)}
        test_neg_samples = []
        count = 0

        while len(triplestore) != count:
            s = torch.randint(nodes, (1,), dtype=torch.int64).item()
            r = torch.randint(edges, (1,), dtype=torch.int64).item()
            o = torch.randint(nodes, (1,), dtype=torch.int64).item()

            if (frozenset([s, r, o]) not in existing_edges) and (s != o):
                test_neg_samples.append([s, r, o])
                existing_edges.add(frozenset([s, r, o]))
                count += 1
            else:
                count += 1

        return test_neg_samples

    def prepare_dataset(self, target_folder, fold):
        """
        Prepare training and test datasets with positive and negative samples.

        Parameters
        ----------
        target_folder : str
            Path to save the samples.
        fold : int
            Cross-validation fold (0 means save samples, else return samples).

        Returns
        -------
        tuple, optional
            test_samples, test_labels, train_samples, train_labels (if fold != 0)
        """
        test_pos_samples = self.g_test.t().tolist()
        train_pos_samples = self.g_train.t().tolist()

        test_neg_samples = self.__create_negative_samples(test_pos_samples)
        train_neg_samples = self.__create_negative_samples(train_pos_samples)

        test_samples = test_pos_samples + test_neg_samples
        test_labels = [True] * len(test_pos_samples) + [False] * len(test_neg_samples)
        train_samples = train_pos_samples + train_neg_samples
        train_labels = [True] * len(train_pos_samples) + [False] * len(train_neg_samples)

        if fold == 0:
            save_file_path_bin = os.path.join(target_folder, "samples.pkl")
            with open(save_file_path_bin, "wb") as f:
                pickle.dump({"test": {"edges": test_samples, "labels": test_labels}}, f, pickle.HIGHEST_PROTOCOL)
        else:
            return test_samples, test_labels, train_samples, train_labels

    def __extract_scalar_from_embeddings(
        self,
        edges,
        embedding_entity,
        embedding_V=None,
        embedding_Q=None,
        embedding_relation=None,
        beta=None,
        gamma=None,
    ):
        """
        Extract scalar scores from embeddings for given edges.

        Parameters
        ----------
        edges : list
            List of edges/triples.
        embedding_entity : torch.Tensor
            Entity embeddings.
        embedding_V : torch.Tensor, optional
            V embeddings for specialized models.
        embedding_Q : torch.Tensor, optional
            Q embeddings for specialized models.
        embedding_relation : torch.Tensor, optional
            Relation embeddings.
        beta : torch.Tensor, optional
            Beta matrix for random effects.
        gamma : torch.Tensor, optional
            Gamma matrix for random effects.

        Returns
        -------
        list
            Computed scalar scores for edges.
        """
        edges = torch.tensor(edges).t()

        if embedding_relation is not None and embedding_V is not None:
            beta = beta[edges[0], edges[1]]
            gamma = gamma[edges[2], edges[1]]
            zv = embedding_V[edges[0], edges[1], :]
            zq = embedding_Q[edges[2], edges[1], :]
            features = (-(1 / 2) * (torch.square(torch.norm(zv - zq, p=2, dim=1))) + gamma + beta).tolist()
        else:
            if beta is not None:
                beta = beta[edges[0], edges[1]]
                gamma = gamma[edges[2], edges[1]]

            if embedding_V is None:
                e = torch.index_select(embedding_entity, 0, edges[0])
                e_t = torch.index_select(embedding_entity, 0, edges[2])
                r = torch.index_select(embedding_relation, 1, edges[1])
                features = (torch.matmul(torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)), e_t.unsqueeze(2)).squeeze() + gamma + beta if beta is not None else torch.matmul(torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)), e_t.unsqueeze(2)).squeeze()).tolist()
            else:
                z = torch.index_select(embedding_entity, 0, edges[0])
                z_t = torch.index_select(embedding_entity, 0, edges[2])
                q = torch.index_select(embedding_Q, 0, edges[1])
                v = torch.index_select(embedding_V, 0, edges[1])
                features = (-(1 / 2) * (torch.square(torch.norm(torch.matmul(z.unsqueeze(1), v).squeeze(1) - torch.matmul(z_t.unsqueeze(1), q).squeeze(1), p=2))) + gamma + beta if beta is not None else -(1 / 2) * (torch.square(torch.norm(torch.matmul(z.unsqueeze(1), v).squeeze(1) - torch.matmul(z_t.unsqueeze(1), q).squeeze(1), p=2)))).tolist()

        return features

    def read_samples(self, file_path):
        """
        Load previously saved samples from a pickle file.

        Parameters
        ----------
        file_path : str
            Path to the pickle file.

        Returns
        -------
        tuple
            test_samples, test_labels
        """
        with open(file_path, "rb") as f:
            data = pickle.load(f)
            return data["test"]["edges"], data["test"]["labels"]

    def metrics_rank(
        self,
        train_samples,
        train_labels,
        test_samples,
        test_labels,
        embedding_entity,
        embedding_relation=None,
        embedding_V=None,
        embedding_Q=None,
        beta=None,
        gamma=None,
    ):
        """
        Compute ranking metrics: MR, MRR, Hits@1, Hits@3, Hits
        Parameters
        ----------
        train_samples : list
            List of training samples (triples).
        train_labels : list
            List of training labels (True/False).   
        test_samples : list
            List of test samples (triples).
        test_labels : list
            List of test labels (True/False).
        embedding_entity : torch.Tensor
            Entity embeddings.
        embedding_relation : torch.Tensor, optional
            Relation embeddings.
        embedding_V : torch.Tensor, optional
            V embeddings for specialized models.
        embedding_Q : torch.Tensor, optional
            Q embeddings for specialized models.
        beta : torch.Tensor, optional
            Beta matrix for random effects.        
        gamma : torch.Tensor, optional
            Gamma matrix for random effects.
        Returns
        -------
        tuple
            mr, mrr, hits1, hits3, hits10
        """

        
        # Calculate the metrics of our model
        pos_test_samples = [
            test_samples[i] for i in range(len(test_labels)) if test_labels[i]
        ]
        pos_train_samples = [
            train_samples[i]
            for i in range(len(train_labels))
            if train_labels[i]
        ]
        rank1 = list()
        rank2 = list()
        size = embedding_entity.shape[0]
        # Calculate the metrics of our model
        for sample in pos_test_samples:
            pos_train_subject = [
                x[0]
                for x in pos_train_samples
                if x[1] == sample[1] and x[2] == sample[2] and x[0] != sample[0]
            ]
            pos_train_object = [
                x[2]
                for x in pos_train_samples
                if x[0] == sample[0] and x[1] == sample[1] and x[2] != sample[2]
            ]
            if embedding_relation is not None and embedding_V is not None:
                entity = size * [sample[0]]
                relation = size * [sample[1]]
                entity_t = size * [sample[2]]

                beta1 = beta[entity, relation]
                gamma1 = gamma[:, sample[1]]

                beta2 = beta[:, sample[1]]
                gamma2 = gamma[entity_t, relation]

                # Calculate the values for (i,k,*)
                edges0 = torch.tensor(sample[0]).repeat(size)
                edges2 = torch.tensor(sample[2]).repeat(size)
                edges1 = torch.tensor(sample[1]).repeat(size)
                edgesall = torch.tensor(list(range(size)))
                zv1 = embedding_V[edges0, edges1, :]
                zq1 = embedding_Q[edgesall, edges1, :]
                val1 = (
                    -(1 / 2) * (torch.square(torch.norm(zv1 - zq1, p=2, dim=1)))
                    + gamma1
                    + beta1
                )

                # Calculate the values for (*,k,j)
                zv2 = embedding_V[edgesall, edges1, :]
                zq2 = embedding_Q[edges2, edges1, :]
                val2 = (
                    -(1 / 2) * (torch.square(torch.norm(zv2 - zq2, p=2, dim=1)))
                    + gamma2
                    + beta2
                )
            else:
                if beta is not None:
                    entity = size * [sample[0]]
                    relation = size * [sample[1]]
                    entity_t = size * [sample[2]]

                    beta1 = beta[entity, relation]
                    gamma1 = gamma[:, sample[1]]

                    beta2 = beta[:, sample[1]]
                    gamma2 = gamma[entity_t, relation]

                if embedding_V is None:
                    # Calculate the values for (i,k,*)
                    e = embedding_entity[sample[0]].repeat(size, 1)
                    r = (
                        embedding_relation[:, sample[1], :]
                        .unsqueeze(1)
                        .repeat(1, size, 1)
                    )
                    e_t = embedding_entity
                    if beta is not None:
                        val1 = (
                            torch.matmul(
                                torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                                e_t.unsqueeze(2),
                            ).squeeze()
                            + gamma1
                            + beta1
                        )
                    else:
                        val1 = torch.matmul(
                            torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                            e_t.unsqueeze(2),
                        ).squeeze()
                    # Calculate the values for (*,k,j)
                    e = embedding_entity
                    e_t = embedding_entity[sample[2]].repeat(size, 1)

                    if beta is not None:
                        val2 = (
                            torch.matmul(
                                torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                                e_t.unsqueeze(2),
                            ).squeeze()
                            + gamma2
                            + beta2
                        )
                    else:
                        val2 = torch.matmul(
                            torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                            e_t.unsqueeze(2),
                        ).squeeze()
                else:
                    # Calculate the values for (i,k,*)
                    z = embedding_entity[sample[0]].repeat(size, 1)
                    q = embedding_Q[sample[1], :, :].unsqueeze(0).repeat(size, 1, 1)
                    v = embedding_V[sample[1], :, :].unsqueeze(0).repeat(size, 1, 1)
                    z_t = embedding_entity

                    if beta is not None:
                        val1 = (
                            -(1 / 2)
                            * (
                                torch.square(
                                    torch.norm(
                                        torch.matmul(z.unsqueeze(1), v).squeeze(1)
                                        - torch.matmul(z_t.unsqueeze(1), q).squeeze(1),
                                        p=2,
                                        dim=1,
                                    )
                                )
                            )
                            + gamma1
                            + beta1
                        )
                    else:
                        val1 = -(1 / 2) * (
                            torch.square(
                                torch.norm(
                                    torch.matmul(z.unsqueeze(1), v).squeeze(1)
                                    - torch.matmul(z_t.unsqueeze(1), q).squeeze(1),
                                    p=2,
                                    dim=1,
                                )
                            )
                        )

                    # Calculate the values for (*,k,j)
                    z = embedding_entity
                    z_t = embedding_entity[sample[2]].repeat(size, 1)

                    if beta is not None:
                        val2 = (
                            -(1 / 2)
                            * (
                                torch.square(
                                    torch.norm(
                                        torch.matmul(z.unsqueeze(1), v).squeeze(1)
                                        - torch.matmul(z_t.unsqueeze(1), q).squeeze(1),
                                        p=2,
                                        dim=1,
                                    )
                                )
                            )
                            + gamma2
                            + beta2
                        )
                    else:
                        val2 = -(1 / 2) * (
                            torch.square(
                                torch.norm(
                                    torch.matmul(z.unsqueeze(1), v).squeeze(1)
                                    - torch.matmul(z_t.unsqueeze(1), q).squeeze(1),
                                    p=2,
                                    dim=1,
                                )
                            )
                        )

            # Filter triplets
            mask1 = torch.ones_like(val1, dtype=torch.bool)
            mask1[pos_train_object] = False
            val1 = val1[mask1]
            mask2 = torch.ones_like(val2, dtype=torch.bool)
            mask2[pos_train_subject] = False
            val2 = val2[mask2]
            count_list_sample2 = [x for x in pos_train_object if x < sample[2]]
            count_below_sample2 = (
                0 if not count_list_sample2 else len(count_list_sample2)
            )
            count_list_sample0 = [x for x in pos_train_subject if x < sample[0]]
            count_below_sample0 = (
                0 if not count_list_sample0 else len(count_list_sample0)
            )
            sample2, sample0 = (
                sample[2] - count_below_sample2,
                sample[0] - count_below_sample0,
            )

            # Calculate the ranks for (i,k,*) and for (*,k,j)
            rank1.append(
                int(
                    torch.where(torch.argsort(val1, descending=True) == sample2)[0][0]
                    + 1
                )
            )
            rank2.append(
                int(
                    torch.where(torch.argsort(val2, descending=True) == sample0)[0][0]
                    + 1
                )
            )

        rank1_tensor = torch.tensor(rank1, dtype=torch.float32)
        rank2_tensor = torch.tensor(rank2, dtype=torch.float32)

        # Calculate mean rank
        mr = (torch.mean(rank1_tensor) + torch.mean(rank2_tensor)) / 2

        # Calculate mean reciprocal rank
        mrr = (torch.mean(1 / rank1_tensor) + torch.mean(1 / rank2_tensor)) / 2

        # Calculate Hits@1, Hits@3, and Hits@10
        hits1 = (
            torch.mean((rank1_tensor <= 1).float())
            + torch.mean((rank2_tensor <= 1).float())
        ) / 2
        hits3 = (
            torch.mean((rank1_tensor <= 3).float())
            + torch.mean((rank2_tensor <= 3).float())
        ) / 2
        hits10 = (
            torch.mean((rank1_tensor <= 10).float())
            + torch.mean((rank2_tensor <= 10).float())
        ) / 2

        return mr.item(), mrr.item(), hits1.item(), hits3.item(), hits10.item()

    def predict(
        self,
        embedding_entity,
        fold,
        test_samples,
        test_labels,
        train_samples=None,
        train_labels=None,
        beta=None,
        gamma=None,
        embedding_Q=None,
        embedding_V=None,
        embedding_relation=None,
    ):
        """
        Predict scores for test samples and compute evaluation metrics.

        Returns
        -------
        dict
            Dictionary containing ROC-AUC, PR-AUC, MR, MRR, and Hits@k scores.
        """
        # Load embeddings if fold=0
        if fold == 0:
            if embedding_V is not None:
                embedding_V = torch.load(embedding_V)
                embedding_Q = torch.load(embedding_Q)
                embedding_entity = torch.load(embedding_entity)
            else:
                embedding_entity = torch.load(embedding_entity)
                embedding_relation = torch.load(embedding_relation)
            if beta is not None:
                beta = torch.load(beta)
                gamma = torch.load(gamma)

        with torch.no_grad():
            test_preds = self.__extract_scalar_from_embeddings(
                edges=test_samples,
                embedding_entity=embedding_entity,
                embedding_relation=embedding_relation,
                embedding_V=embedding_V,
                embedding_Q=embedding_Q,
                beta=beta,
                gamma=gamma,
            )

            if train_samples is not None:
                train_preds = self.__extract_scalar_from_embeddings(
                    edges=train_samples,
                    embedding_entity=embedding_entity,
                    embedding_relation=embedding_relation,
                    embedding_V=embedding_V,
                    embedding_Q=embedding_Q,
                    beta=beta,
                    gamma=gamma,
                )

            mr, mrr, hits1, hits3, hits10 = self.metrics_rank(
                train_samples=train_samples,
                train_labels=train_labels,
                test_samples=test_samples,
                test_labels=test_labels,
                embedding_entity=embedding_entity,
                embedding_relation=embedding_relation,
                embedding_V=embedding_V,
                embedding_Q=embedding_Q,
                beta=beta,
                gamma=gamma,
            )

        scores = {}
        if train_samples is not None:
            train_roc = roc_auc_score(y_true=train_labels, y_score=train_preds)
            print("Train ROC-AUC result:", train_roc)
            scores["Train ROC-AUC"] = train_roc

        test_roc = roc_auc_score(y_true=test_labels, y_score=test_preds)
        precision, recall, _ = precision_recall_curve(y_true=test_labels, probas_pred=test_preds)
        auc_precision_recall = auc(recall, precision)

        print("ROC-AUC result:", test_roc)
        print("PR-AUC result:", auc_precision_recall)
        print("MR result:", mr)
        print("MRR result:", mrr)
        print("HITS@1 result:", hits1)
        print("HITS@3 result:", hits3)
        print("HITS@10 result:", hits10)

        scores.update({
            "ROC-AUC": test_roc,
            "PR-AUC": auc_precision_recall,
            "MR": mr,
            "MRR": mrr,
            "HITS@1": hits1,
            "HITS@3": hits3,
            "HITS@10": hits10
        })

        return scores
