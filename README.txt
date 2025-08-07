1) Crop bounding boxes from Anemo Robotics dataset:
# original
python3 crop_bbs.py --images_dir path_to_MOSAR_dataset/MOSAR-dataset_v1_01-29-2025/datasets/mosar-all-cameras-2024/valid/images/ --labels_dir path_to_MOSAR_dataset/MOSAR-dataset_v1_01-29-2025/datasets/mosar-all-cameras-2024/valid/labels/ --output_dir crop-bbs_all_cameras_valid/class_0/crops --class_ids 0
#for validation data
python3 crop_bbs.py --images_dir /Users/alteafogh/Documents/ITU/summer/data/valid/images --labels_dir /Users/alteafogh/Documents/ITU/summer/data/valid/labels --output_dir ../crop-bbs_all_cameras_valid/class_all/crops
# for train data
python3 crop_bbs.py --images_dir /Users/alteafogh/Documents/ITU/summer/data/train/images --labels_dir /Users/alteafogh/Documents/ITU/summer/data/train/labels --output_dir crop-bbs_all_cameras_train/class_all/crops 

## I have chosen for all classes, but when I try to deal witht he fish class, I can just choose that one 

2) Extract embeddings using different approaches:

ResNet50:
# original
python3 extract_embeddings_megadescriptor.py --image_dir crop-bbs_all_cameras_valid/class_0/crops/ --output_file crop-bbs_all_cameras_valid/class_0/megadescriptor_embeddings
#for validation data
python3 extract_embeddings.py --image_dir crop-bbs_all_cameras_valid/class_2/crops/ --output_file crop-bbs_all_cameras_valid/class_2/resnet_embeddings
#for training data
python3 extract_embeddings.py --image_dir crop-bbs_all_cameras_train/class_all/crops/ --output_file crop-bbs_all_cameras_train/class_all/resnet_embeddings_train

#class 0
python3 extract_embeddings.py --image_dir crop-bbs_all_cameras_train/class_9/crops/ --output_file crop-bbs_all_cameras_train/class_9/resnet_embeddings_train_9

MegaDescriptor:
python3 extract_embeddings_megadescriptor.py --image_dir crop-bbs_all_cameras_valid/class_0/crops/ --output_file crop-bbs_all_cameras_valid/class_0/megadescriptor_embeddings

# for train data all classes

python3 extract_embeddings_megadescriptor.py --image_dir ../crop-bbs_all_cameras_train/class_all/crops --output_file ../crop-bbs_all_cameras_train/class_all/megadescriptor_embeddings_train


Dino V2:
python3 extract_embeddings_dinov2.py --image_dir crop-bbs_all_cameras_valid/class_0/crops/ --output_file crop-bbs_all_cameras_valid/class_0/dinov2_embeddings


3) Cluster embeddings (only K-means for now) and save output to "mosaics" folder:

python3 cluster_embeddings.py --embedding_file /Users/alteafogh/Documents/ITU/summer/for-altea/crop-bbs_all_cameras_valid/class_2/resnet_embeddings.npz --n_clusters 50

4) tsne

python3 t-sne_kmeans.py --embedding_file crop-bbs_all_cameras_valid/class_2/resnet_embeddings.npz --output_file t-sne_vis.png --n_clusters 50

tsne with kmeans, testing the 10 clusters
python3 t-sne_kmeans.py --embedding_file crop-bbs_all_cameras_train/class_all/resnet_embeddings_train.npz --output_file tsne_kmeans_10c.png --n_clusters 10

5) t-sne with DBSCAN
first figure out the epsilon with k-plot.py

python3 k-plot.py --embedding_file crop-bbs_all_cameras_valid/class_2/resnet_embeddings.npz --k 5 --output_file k-plot


6) tsne with HDBSCAN

python3 hdbscan_tsne.py --embedding_file crop-bbs_all_cameras_train/class_all/resnet_embeddings_train.npz --output_file hdbscan_tsne.png






a) HDBSCAN by itself
it runs hdbscan on the embeddings file to find meaningful clusters. chosen as it works with different densities and hierarchies of the data. computationally expensive
(hopefully has a progress bar, no it doesn't )
python3 hdbscan_clustering.py --embedding_file crop-bbs_all_cameras_train/class_all/resnet_embeddings_train.npz --output_file hdbscan_clusters.npz


hdbscan with megadescriptor_embeddings
python3 hdbscan_clustering.py --embedding_file ../crop-bbs_all_cameras_train/class_all/megadescriptor_embeddings_train.npz --output_file hdbscan_clusters_megadescriptor.npz


# trying only on class 1
python3 hdbscan_clustering.py --embedding_file crop-bbs_all_cameras_train/class_1/resnet_embeddings_train_1.npz --output_file hdbscan_clusters_class_1.npz

# trying only on class 3
python3 hdbscan_clustering.py --embedding_file crop-bbs_all_cameras_train/class_3/resnet_embeddings_train_3.npz --output_file hdbscan_clusters_class_3.npz


b) TSNE visualisation by itself. takes the clustering file from hdbscan, and any other I guess, and visualises it 

python3 tsne.py --clustered_file hdbscan_clusters_class_1.npz --output_file hdbscan_tsne_class_3.png

c ) Adjusted Mutual Information calculation
takes the cluster file, the labels directory, and calculates the AMI which allows to see how well the clusters have worked

python3 ami.py --clustered_file ../cluster_files/hdbscan_clusters.npz ->0.0398
--> this gives 0.1358
AMI for megadescriptor_embeddings
python3 ami.py --clustered_file ../cluster_files/hdbscan_clusters_megadescriptor.npz -->0.0043
python3 ami.py --clustered_file ../cluster_files/pca_hdbscan_megadescriptor.npz  --> 0.0010



i) run pca_hdbscan_clustering for hdb after pca, so I can calculate hdbscan faster (like by a huge lot)
python3 pca_hdbscan_clustering.py --embedding_file crop-bbs_all_cameras_train/class_all/resnet_embeddings_train.npz --output_file pca_hdbscan.npz
python3 pca_hdbscan_clustering.py --embedding_file /Users/alteafogh/Documents/ITU/summer/data/crop-bbs_all_cameras_train/class_all/megadescriptor_embeddings_train.npz --output_file pca_hdbscan_megadescriptor.npz


ii) run tsne_after_pca to see results, the embeddings should be in the original space
python3 tsne_after_pca.py --embedding_file crop-bbs_all_cameras_train/class_all/resnet_embeddings_train.npz --cluster_file pca_hdbscan.npz --output_plot tsne_cluster_after_pca.png


iii) getting the AMI

0.0077


KMEANS clustering
for megadescriptor
python3 k_means.py --embedding_file /Users/alteafogh/Documents/ITU/summer/data/crop-bbs_all_cameras_train/class_all/megadescriptor_embeddings_train.npz --n_clusters 10 --output_file ../cluster_files/k_means_clusters_megadescriptor.npz
for resnet50
python3 k_means.py --embedding_file /Users/alteafogh/Documents/ITU/summer/data/crop-bbs_all_cameras_train/class_all/resnet_embeddings_train.npz --n_clusters 10 --output_file ../cluster_files/k_means_clusters_resnet.npz


# ami from k-means megadescriptor 10 classes  --> 0.0270
python3 ami.py --clustered_file ../cluster_files/k_means_clusters_megadescriptor.npz
# ami from k-means resnet 10 classes  --> 0.0279
python3 ami.py --clustered_file ../cluster_files/k_means_clusters_resnet.npz

## getting AMI from tsne-kmeans with 10 clusters
python3 t-sne_kmeans.py --embedding_file /Users/alteafogh/Documents/ITU/summer/data/crop-bbs_all_cameras_train/class_all/resnet_embeddings_train.npz --output_file ../visual_results/tsne_kmeans_10c_2.png --n_clusters 10




Agglomerative clustering

python3 agglomerative_clustering.py --embedding_file crop-bbs_all_cameras_train/class_all/resnet_embeddings_train.npz --n_clusters 10 --output_file agglomerative_clusters_all.npz

Ami for agglomerative clustering:
python3 ami.py --clustered_file ../cluster_files/agglomerative_clusters_all.npz
0.0321



finetuning RESNET 50

python3 Resnet_training_2.py --train_dir ../crop-bbs_all_cameras_train/class_all/crops --test_dir ../crop-bbs_all_cameras_valid/class_all/crops --epochs 10 --output_model resnet50.pt

with the other versions
python3 Resnet50_training_1.py --train_dir ../crop-bbs_all_cameras_train/class_all/crops --test_dir ../crop-bbs_all_cameras_valid/class_all/crops --epochs 10 --batch_size 32 --output_model resnet50_finetuned.pt